"""Measure Apple Silicon NumPy and native-cpp performance reproducibly.

Captures sanitized host metadata (no username or home-directory paths),
kernel-level ``tv_l1_deconvolve`` timings on deterministic synthetic shapes,
and end-to-end timings on the four committed public benchmark datasets using
each dataset's exact ``selected_config`` from ``showcase/benchmark/<id>/run.json``.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import shutil
from statistics import median
import subprocess
import sys
import tempfile
from time import perf_counter
from typing import Any

import cv2
import numpy as np
import scipy

from disparity_deblur import native_cpp_backend
from disparity_deblur.backends import backend_status
from disparity_deblur.config import PipelineConfig
from disparity_deblur.image_io import read_input_image
from disparity_deblur.pipeline import DisparityDeblurPipeline, run_pipeline
from disparity_deblur.restoration import tv_l1_deconvolve

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "benchmarks" / "apple_silicon_m6.json"
MEASURED_BACKENDS = ("numpy", "native-cpp")
PUBLIC_DATASET_IDS = (
    "gopro-flower",
    "01_df2_object_motion",
    "02_building_low_light",
    "05_new1_parking",
)
KERNEL_SEED = 20260715
KERNEL_CASES: tuple[dict[str, Any], ...] = (
    {
        "id": "256x256_pow2_unpadded",
        "height": 256,
        "width": 256,
        "kernel_size": 15,
        "beta_max": 8.0,
        "data_weight": 160.0,
        "boundary_padding": 0,
        "note": "Power-of-two FFT domain without reflection padding.",
    },
    {
        "id": "512x512_pow2_unpadded",
        "height": 512,
        "width": 512,
        "kernel_size": 17,
        "beta_max": 8.0,
        "data_weight": 160.0,
        "boundary_padding": 0,
        "note": "Power-of-two FFT domain without reflection padding.",
    },
    {
        "id": "512x396_rect_default_pad",
        "height": 512,
        "width": 396,
        "kernel_size": 15,
        "beta_max": 8.0,
        "data_weight": 160.0,
        "boundary_padding": None,
        "note": "Rectangular frame with default reflection padding (kernel_size - 1 per side).",
    },
    {
        "id": "512x768_rect_default_pad",
        "height": 512,
        "width": 768,
        "kernel_size": 17,
        "beta_max": 8.0,
        "data_weight": 160.0,
        "boundary_padding": None,
        "note": "Rectangular frame with default reflection padding (kernel_size - 1 per side).",
    },
)


def _run_command(command: list[str]) -> str | None:
    """Return stripped stdout from a read-only probe command, or None on failure."""

    try:
        completed = subprocess.run(
            command,
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    output = completed.stdout.strip()
    return output or None


def _sysctl(key: str) -> str | None:
    """Read a macOS sysctl key without exposing host or user paths."""

    return _run_command(["sysctl", "-n", key])


def _sha256(path: Path) -> str:
    """Compute the SHA-256 hex digest of a file."""

    digest = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _is_power_of_two(value: int) -> bool:
    """Return True when value is a positive power of two."""

    return value > 0 and (value & (value - 1)) == 0


def _summarize_timings(runs: list[float]) -> dict[str, Any]:
    """Return exact summary statistics from measured wall-clock durations."""

    return {
        "median_seconds": float(median(runs)),
        "min_seconds": float(min(runs)),
        "max_seconds": float(max(runs)),
        "runs_seconds": [float(value) for value in runs],
    }


def _to_uint8(image: np.ndarray) -> np.ndarray:
    """Quantize a normalized RGB float image identically to image_io."""

    return np.rint(np.clip(image, 0.0, 1.0) * 255.0).astype(np.uint8)


def collect_host_metadata() -> dict[str, Any]:
    """Collect sanitized hardware and toolchain versions without user/path data."""

    chip = _sysctl("machdep.cpu.brand_string") or platform.processor() or "unknown"
    memsize_raw = _sysctl("hw.memsize")
    ram_gb = (
        round(int(memsize_raw) / (1024**3))
        if memsize_raw is not None and memsize_raw.isdigit()
        else None
    )

    mac_ver = platform.mac_ver()[0] if sys.platform == "darwin" else ""
    os_name = f"macOS {mac_ver}" if mac_ver else f"{platform.system()} {platform.release()}"
    os_build = _run_command(["sw_vers", "-buildVersion"]) if sys.platform == "darwin" else None

    compiler_raw = _run_command(["clang++", "--version"])
    compiler_version = compiler_raw.splitlines()[0].strip() if compiler_raw else "unknown"

    return {
        "chip": chip,
        "architecture": platform.machine(),
        "os": os_name,
        "os_version": mac_ver or platform.release(),
        "os_build": os_build,
        "cpu_cores": os.cpu_count(),
        "ram_gb": ram_gb,
        "python_version": platform.python_version(),
        "compiler_version": compiler_version,
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
        "opencv_version": cv2.__version__,
    }


def collect_backend_metadata(status: dict[str, bool]) -> dict[str, Any]:
    """Record measured, unmeasured, and unimplemented backend coverage."""

    return {
        "numpy": {
            "status": "measured",
            "available": bool(status["numpy"]),
            "implementation": f"NumPy {np.__version__} pocketfft (float64)",
        },
        "native-cpp": {
            "status": "measured",
            "available": bool(status["native-cpp"]),
            "implementation": native_cpp_backend.implementation_info(),
        },
        "cuda": {
            "status": "not_measured_on_host",
            "reason": "No NVIDIA GPU / CUDA runtime on Apple Silicon host",
        },
        "metal": {
            "status": "not_implemented",
            "reason": "Repository provides numpy, native-cpp (CPU C++17), and optional cuda (CuPy) backends only",
        },
    }


def benchmark_kernels(
    *,
    warmup: int,
    repeats: int,
) -> list[dict[str, Any]]:
    """Measure kernel-level tv_l1_deconvolve across deterministic RGB shapes."""

    results: list[dict[str, Any]] = []
    for case in KERNEL_CASES:
        height = int(case["height"])
        width = int(case["width"])
        kernel_size = int(case["kernel_size"])
        beta_max = float(case["beta_max"])
        data_weight = float(case["data_weight"])
        boundary_padding = case["boundary_padding"]
        effective_padding = (
            kernel_size - 1 if boundary_padding is None else int(boundary_padding)
        )
        fft_height = height + 2 * effective_padding
        fft_width = width + 2 * effective_padding

        rng = np.random.default_rng(KERNEL_SEED)
        image = rng.random((height, width, 3))
        kernel = np.zeros((kernel_size, kernel_size), dtype=np.float64)
        center = kernel_size // 2
        radius = max(1, kernel_size // 4)
        kernel[center, center - radius : center + radius + 1] = 1.0
        kernel /= kernel.sum()

        outputs: dict[str, np.ndarray] = {}
        backend_records: dict[str, dict[str, Any]] = {}
        for backend in MEASURED_BACKENDS:
            for _ in range(warmup):
                tv_l1_deconvolve(
                    image,
                    kernel,
                    data_weight=data_weight,
                    beta_max=beta_max,
                    boundary_padding=boundary_padding,
                    backend=backend,
                )
            durations: list[float] = []
            output: np.ndarray | None = None
            for _ in range(repeats):
                started = perf_counter()
                output = tv_l1_deconvolve(
                    image,
                    kernel,
                    data_weight=data_weight,
                    beta_max=beta_max,
                    boundary_padding=boundary_padding,
                    backend=backend,
                )
                durations.append(perf_counter() - started)
            assert output is not None
            outputs[backend] = output
            backend_records[backend] = _summarize_timings(durations)

        reference = outputs["numpy"]
        for backend in MEASURED_BACKENDS:
            max_abs_error = float(np.max(np.abs(outputs[backend] - reference)))
            if max_abs_error > 1e-8:
                raise RuntimeError(
                    f"kernel parity exceeded 1e-8 on {case['id']} ({backend}): "
                    f"{max_abs_error:.3e}"
                )
            backend_records[backend]["max_abs_error_vs_numpy"] = max_abs_error

        numpy_median = backend_records["numpy"]["median_seconds"]
        native_median = backend_records["native-cpp"]["median_seconds"]
        results.append(
            {
                "id": case["id"],
                "shape": [height, width, 3],
                "kernel_size": kernel_size,
                "beta_max": beta_max,
                "data_weight": data_weight,
                "boundary_padding": boundary_padding,
                "effective_boundary_padding": effective_padding,
                "effective_fft_shape": [fft_height, fft_width],
                "fft_is_power_of_two": (
                    _is_power_of_two(fft_height) and _is_power_of_two(fft_width)
                ),
                "note": case["note"],
                "backends": backend_records,
                "native_cpp_speedup_vs_numpy": float(numpy_median / native_median),
            }
        )
    return results


def benchmark_pipelines(
    *,
    warmup: int,
    repeats: int,
) -> list[dict[str, Any]]:
    """Measure end-to-end restoration on the four committed public datasets."""

    results: list[dict[str, Any]] = []
    # Keep temporary pipeline artifacts inside the repository working directory
    # (never /tmp) and clean them up immediately after verification.
    with tempfile.TemporaryDirectory(
        dir=ROOT,
        prefix=".measure_apple_silicon_",
    ) as scratch_root_str:
        scratch_root = Path(scratch_root_str)
        for dataset_id in PUBLIC_DATASET_IDS:
            run_json_path = ROOT / "showcase" / "benchmark" / dataset_id / "run.json"
            run_meta = json.loads(run_json_path.read_text(encoding="utf-8"))
            selected_config = dict(run_meta["selected_config"])
            input_checksums = run_meta["input_checksums"]

            blurred_path = (
                ROOT / "benchmarks" / "public-assets" / dataset_id / "blurred.png"
            )
            noisy_path = (
                ROOT / "benchmarks" / "public-assets" / dataset_id / "noisy.png"
            )
            showcase_result_path = (
                ROOT / "showcase" / "benchmark" / dataset_id / "result.png"
            )

            if _sha256(blurred_path) != input_checksums["blurred"]:
                raise RuntimeError(f"blurred.png checksum mismatch for {dataset_id}")
            if _sha256(noisy_path) != input_checksums["noisy"]:
                raise RuntimeError(f"noisy.png checksum mismatch for {dataset_id}")

            blurred = read_input_image(blurred_path)
            noisy = read_input_image(noisy_path)
            showcase_result = read_input_image(showcase_result_path)
            height, width = blurred.shape[:2]
            base_config = PipelineConfig(**selected_config)
            effective_padding = base_config.effective_boundary_padding
            fft_height = height + 2 * effective_padding
            fft_width = width + 2 * effective_padding

            process_records: dict[str, dict[str, Any]] = {}
            process_outputs: dict[str, Any] = {}
            run_pipeline_records: dict[str, dict[str, Any]] = {}
            persisted_restored: dict[str, np.ndarray] = {}

            for backend in MEASURED_BACKENDS:
                config = replace(base_config, backend=backend)
                pipeline = DisparityDeblurPipeline(config)

                for _ in range(warmup):
                    pipeline.process(blurred, noisy)
                process_durations: list[float] = []
                last_result = None
                for _ in range(repeats):
                    started = perf_counter()
                    last_result = pipeline.process(blurred, noisy)
                    process_durations.append(perf_counter() - started)
                assert last_result is not None
                process_outputs[backend] = last_result
                process_records[backend] = _summarize_timings(process_durations)

                for w_idx in range(warmup):
                    out_dir = scratch_root / dataset_id / backend / f"warmup_{w_idx}"
                    run_pipeline(
                        blurred_path,
                        noisy_path,
                        output_dir=out_dir,
                        config=config,
                    )
                    shutil.rmtree(out_dir)

                io_durations: list[float] = []
                last_restored_png: np.ndarray | None = None
                for r_idx in range(repeats):
                    out_dir = scratch_root / dataset_id / backend / f"run_{r_idx}"
                    started = perf_counter()
                    run_pipeline(
                        blurred_path,
                        noisy_path,
                        output_dir=out_dir,
                        config=config,
                    )
                    io_durations.append(perf_counter() - started)
                    if r_idx == repeats - 1:
                        last_restored_png = read_input_image(out_dir / "restored.png")
                    shutil.rmtree(out_dir)
                assert last_restored_png is not None
                persisted_restored[backend] = last_restored_png
                run_pipeline_records[backend] = _summarize_timings(io_durations)

            np_result = process_outputs["numpy"]
            cpp_result = process_outputs["native-cpp"]

            deconvolved_max_abs_error = float(
                np.max(np.abs(cpp_result.deconvolved - np_result.deconvolved))
            )
            restored_max_abs_error = float(
                np.max(np.abs(cpp_result.restored - np_result.restored))
            )
            png_max_abs_error = float(
                np.max(
                    np.abs(
                        persisted_restored["native-cpp"].astype(np.float64)
                        - persisted_restored["numpy"].astype(np.float64)
                    )
                )
            )
            png_max_uint8_diff = int(
                np.max(
                    np.abs(
                        _to_uint8(persisted_restored["native-cpp"]).astype(np.int16)
                        - _to_uint8(persisted_restored["numpy"]).astype(np.int16)
                    )
                )
            )
            showcase_uint8_diff_numpy = int(
                np.max(
                    np.abs(
                        _to_uint8(persisted_restored["numpy"]).astype(np.int16)
                        - _to_uint8(showcase_result).astype(np.int16)
                    )
                )
            )
            showcase_uint8_diff_native = int(
                np.max(
                    np.abs(
                        _to_uint8(persisted_restored["native-cpp"]).astype(np.int16)
                        - _to_uint8(showcase_result).astype(np.int16)
                    )
                )
            )

            if deconvolved_max_abs_error > 1e-8:
                raise RuntimeError(
                    f"pipeline deconvolved parity exceeded 1e-8 on {dataset_id}: "
                    f"{deconvolved_max_abs_error:.3e}"
                )
            if png_max_uint8_diff != 0:
                raise RuntimeError(
                    f"persisted restored.png uint8 diff is non-zero on {dataset_id}: "
                    f"{png_max_uint8_diff}"
                )

            unique_kernels = {
                (
                    estimate.kernel.shape,
                    estimate.kernel.dtype.str,
                    np.ascontiguousarray(estimate.kernel).tobytes(),
                )
                for estimate in np_result.kernels
            }

            process_records["numpy"]["deconvolved_max_abs_error_vs_numpy"] = 0.0
            process_records["numpy"]["restored_max_abs_error_vs_numpy"] = 0.0
            process_records["native-cpp"]["deconvolved_max_abs_error_vs_numpy"] = (
                deconvolved_max_abs_error
            )
            process_records["native-cpp"]["restored_max_abs_error_vs_numpy"] = (
                restored_max_abs_error
            )

            run_pipeline_records["numpy"]["restored_png_max_abs_error_vs_numpy"] = 0.0
            run_pipeline_records["numpy"]["restored_png_max_uint8_diff_vs_numpy"] = 0
            run_pipeline_records["native-cpp"]["restored_png_max_abs_error_vs_numpy"] = (
                png_max_abs_error
            )
            run_pipeline_records["native-cpp"]["restored_png_max_uint8_diff_vs_numpy"] = (
                png_max_uint8_diff
            )

            process_np_med = process_records["numpy"]["median_seconds"]
            process_cpp_med = process_records["native-cpp"]["median_seconds"]
            io_np_med = run_pipeline_records["numpy"]["median_seconds"]
            io_cpp_med = run_pipeline_records["native-cpp"]["median_seconds"]

            results.append(
                {
                    "id": dataset_id,
                    "shape": [height, width, 3],
                    "input_files": {
                        "blurred": f"benchmarks/public-assets/{dataset_id}/blurred.png",
                        "noisy": f"benchmarks/public-assets/{dataset_id}/noisy.png",
                    },
                    "config_source": f"showcase/benchmark/{dataset_id}/run.json",
                    "kernel_size": base_config.kernel_size,
                    "beta_max": base_config.beta_max,
                    "data_weight": base_config.data_weight,
                    "boundary_padding": base_config.boundary_padding,
                    "effective_boundary_padding": effective_padding,
                    "effective_fft_shape": [fft_height, fft_width],
                    "fft_is_power_of_two": (
                        _is_power_of_two(fft_height) and _is_power_of_two(fft_width)
                    ),
                    "regions_count": len(np_result.kernels),
                    "unique_kernels_count": len(unique_kernels),
                    "process": {
                        "description": "In-memory DisparityDeblurPipeline.process() (apples-to-apples with BenchmarkRunner runtime_seconds).",
                        "backends": process_records,
                        "native_cpp_speedup_vs_numpy": float(
                            process_np_med / process_cpp_med
                        ),
                    },
                    "run_pipeline": {
                        "description": "Full end-to-end run_pipeline() including PNG load, restoration, and full artifact export to a cleaned temporary directory.",
                        "backends": run_pipeline_records,
                        "native_cpp_speedup_vs_numpy": float(io_np_med / io_cpp_med),
                    },
                    "parity": {
                        "deconvolved_max_abs_error_vs_numpy": deconvolved_max_abs_error,
                        "restored_max_abs_error_vs_numpy": restored_max_abs_error,
                        "restored_png_max_abs_error_vs_numpy": png_max_abs_error,
                        "restored_png_max_uint8_diff_vs_numpy": png_max_uint8_diff,
                        "restored_png_max_uint8_diff_vs_showcase_numpy": showcase_uint8_diff_numpy,
                        "restored_png_max_uint8_diff_vs_showcase_native_cpp": showcase_uint8_diff_native,
                    },
                }
            )

    if Path(scratch_root_str).exists():
        raise RuntimeError("temporary scratch directory was not cleaned up")
    return results


def load_committed_baseline_2026_07_15() -> dict[str, Any]:
    """Load verbatim 2026-07-15 showcase baseline runtimes without modifying them."""

    benchmark_path = ROOT / "showcase" / "benchmark" / "benchmark.json"
    summary_path = ROOT / "showcase" / "benchmark" / "SUMMARY.md"
    payload = json.loads(benchmark_path.read_text(encoding="utf-8"))
    summary_text = summary_path.read_text(encoding="utf-8")

    by_id = {entry["id"]: entry for entry in payload["datasets"]}
    datasets: list[dict[str, Any]] = []
    for dataset_id in PUBLIC_DATASET_IDS:
        entry = by_id[dataset_id]
        runtime_seconds = float(entry["runtime_seconds"])
        summary_runtime_str = f"{runtime_seconds:.3f}"
        if f"| {dataset_id} |" not in summary_text or f"| {summary_runtime_str} |" not in summary_text:
            raise RuntimeError(
                f"committed SUMMARY.md does not match benchmark.json runtime for {dataset_id}"
            )
        datasets.append(
            {
                "id": dataset_id,
                "objective_type": entry["objective_type"],
                "output_size": entry["output_size"],
                "backend": entry["selected_config"]["backend"],
                "runtime_seconds": runtime_seconds,
                "summary_runtime_seconds": float(summary_runtime_str),
                "metrics": entry["metrics"],
                "baseline_metrics": entry["baseline_metrics"],
            }
        )

    return {
        "source_files": [
            "showcase/benchmark/benchmark.json",
            "showcase/benchmark/SUMMARY.md",
        ],
        "recorded_date": "2026-07-15",
        "hardware_recorded": False,
        "measurement_scope": (
            "Single-run in-memory DisparityDeblurPipeline.process() runtime "
            "recorded by BenchmarkRunner._run_dataset on an unrecorded host."
        ),
        "datasets": datasets,
    }


def _assert_sanitized(serialized: str) -> None:
    """Guarantee that serialized output contains no local user paths or usernames."""

    assert "/Users/" not in serialized, "serialized JSON must not contain '/Users/'"
    assert "/home/" not in serialized, "serialized JSON must not contain '/home/'"
    home_str = str(Path.home())
    if home_str:
        assert home_str not in serialized, "serialized JSON must not contain home path"
    home_name = Path.home().name
    if len(home_name) >= 4:
        assert (
            home_name.lower() not in serialized.lower()
        ), "serialized JSON must not contain local username"


def main() -> None:
    """Run kernel and end-to-end benchmarks and write sanitized JSON output."""

    parser = argparse.ArgumentParser(
        description=(
            "Measure Apple Silicon NumPy and native-cpp performance on "
            "deterministic kernels and the four committed public datasets."
        )
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Destination JSON path (default: benchmarks/apple_silicon_m6.json).",
    )
    parser.add_argument("--kernel-warmup", type=int, default=1)
    parser.add_argument("--kernel-repeats", type=int, default=5)
    parser.add_argument("--pipeline-warmup", type=int, default=1)
    parser.add_argument("--pipeline-repeats", type=int, default=3)
    args = parser.parse_args()

    if args.kernel_warmup < 0 or args.kernel_repeats < 1:
        raise ValueError("kernel warmup must be >= 0 and repeats must be >= 1")
    if args.pipeline_warmup < 0 or args.pipeline_repeats < 1:
        raise ValueError("pipeline warmup must be >= 0 and repeats must be >= 1")

    status = backend_status()
    if not status["numpy"] or not status["native-cpp"]:
        raise RuntimeError(
            "Both numpy and native-cpp backends must be available; "
            f"current backend_status()={status}"
        )

    report = {
        "schema_version": 1,
        "measured_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "host": collect_host_metadata(),
        "backend_status": status,
        "backends": collect_backend_metadata(status),
        "methodology": {
            "timer": "time.perf_counter",
            "kernel_seed": KERNEL_SEED,
            "kernel_warmup": args.kernel_warmup,
            "kernel_repeats": args.kernel_repeats,
            "pipeline_warmup": args.pipeline_warmup,
            "pipeline_repeats": args.pipeline_repeats,
            "privacy": {
                "usernames_or_home_paths_recorded": False,
                "temporary_outputs_cleaned": True,
            },
        },
        "kernel_benchmarks": benchmark_kernels(
            warmup=args.kernel_warmup,
            repeats=args.kernel_repeats,
        ),
        "pipeline_benchmarks": benchmark_pipelines(
            warmup=args.pipeline_warmup,
            repeats=args.pipeline_repeats,
        ),
        "committed_baseline_2026_07_15": load_committed_baseline_2026_07_15(),
    }

    serialized = json.dumps(report, indent=2) + "\n"
    _assert_sanitized(serialized)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(serialized, encoding="utf-8")
    print(f"Wrote {args.output.relative_to(ROOT) if args.output.is_relative_to(ROOT) else args.output}")


if __name__ == "__main__":
    main()
