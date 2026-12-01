"""Convert committed benchmark PNGs into paired WebP slider assets via ffmpeg."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import shutil
import struct
import subprocess


@dataclass(frozen=True)
class AssetSpec:
    """Mapping from a committed source PNG to a generated WebP slider asset."""

    scene: str
    output_name: str
    source_relpath: str


SLIDER_ASSETS: tuple[AssetSpec, ...] = (
    AssetSpec("05_new1_parking", "blurred.webp", "showcase/benchmark/05_new1_parking/blurred.png"),
    AssetSpec("05_new1_parking", "result.webp", "showcase/benchmark/05_new1_parking/result.png"),
    AssetSpec("05_new1_parking", "noisy.webp", "showcase/benchmark/05_new1_parking/noisy.png"),
    AssetSpec("mat3-living-room", "blurred.webp", "benchmarks/public-assets/mat3-living-room/blurred.png"),
    AssetSpec("mat3-living-room", "result.webp", "benchmarks/public-assets/mat3-living-room/restored.png"),
    AssetSpec("mat3-living-room", "noisy.webp", "benchmarks/public-assets/mat3-living-room/noisy.png"),
    AssetSpec("02_building_low_light", "blurred.webp", "showcase/benchmark/02_building_low_light/blurred.png"),
    AssetSpec("02_building_low_light", "result.webp", "showcase/benchmark/02_building_low_light/result.png"),
    AssetSpec("02_building_low_light", "noisy.webp", "showcase/benchmark/02_building_low_light/noisy.png"),
    AssetSpec("01_df2_object_motion", "blurred.webp", "showcase/benchmark/01_df2_object_motion/blurred.png"),
    AssetSpec("01_df2_object_motion", "result.webp", "showcase/benchmark/01_df2_object_motion/result.png"),
    AssetSpec("01_df2_object_motion", "noisy.webp", "showcase/benchmark/01_df2_object_motion/noisy.png"),
    AssetSpec("gopro-flower", "blurred.webp", "showcase/benchmark/gopro-flower/blurred.png"),
    AssetSpec("gopro-flower", "result.webp", "showcase/benchmark/gopro-flower/result.png"),
    AssetSpec("gopro-flower", "noisy.webp", "showcase/benchmark/gopro-flower/noisy.png"),
    AssetSpec("gopro-flower", "reference.webp", "showcase/benchmark/gopro-flower/reference.png"),
)

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def resolve_ffmpeg(explicit_path: str | None = None) -> str:
    """Locate the ffmpeg executable without relying on third-party packages."""
    candidates: list[str] = []
    if explicit_path:
        candidates.append(explicit_path)
    which_ffmpeg = shutil.which("ffmpeg")
    if which_ffmpeg:
        candidates.append(which_ffmpeg)
    candidates.extend(("/opt/homebrew/bin/ffmpeg", "/usr/local/bin/ffmpeg", "/usr/bin/ffmpeg"))

    for candidate in candidates:
        if Path(candidate).is_file():
            return candidate
    raise FileNotFoundError("ffmpeg executable not found; pass --ffmpeg or install ffmpeg")


def read_png_dimensions(path: Path) -> tuple[int, int]:
    """Read (width, height) from a PNG IHDR chunk using stdlib only."""
    header = path.read_bytes()[:24]
    if len(header) < 24 or header[:8] != PNG_SIGNATURE:
        raise ValueError(f"Not a valid PNG file: {path}")
    width, height = struct.unpack(">II", header[16:24])
    return width, height


def verify_webp_header(path: Path) -> None:
    """Confirm that the written file starts with a valid RIFF/WEBP signature."""
    header = path.read_bytes()[:12]
    if len(header) < 12 or header[:4] != b"RIFF" or header[8:12] != b"WEBP":
        raise ValueError(f"Generated file is not valid WebP: {path}")


def convert_png_to_webp(
    *,
    ffmpeg_bin: str,
    source: Path,
    destination: Path,
    quality: int,
) -> None:
    """Convert a single PNG to WebP without altering the source image."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg_bin,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(source),
        "-frames:v",
        "1",
        "-c:v",
        "libwebp",
        "-quality",
        str(quality),
        "-compression_level",
        "6",
        str(destination),
    ]
    subprocess.run(cmd, check=True)
    verify_webp_header(destination)


def prepare_slider_assets(
    *,
    repo_root: Path,
    output_dir: Path,
    quality: int = 92,
    ffmpeg_path: str | None = None,
) -> list[Path]:
    """Generate all paired WebP assets for the interactive before/after slider."""
    if not 1 <= quality <= 100:
        raise ValueError("quality must be between 1 and 100")

    ffmpeg_bin = resolve_ffmpeg(ffmpeg_path)
    scene_dims: dict[str, tuple[int, int]] = {}
    written: list[Path] = []

    for spec in SLIDER_ASSETS:
        source = repo_root / spec.source_relpath
        if not source.is_file():
            raise FileNotFoundError(f"Missing committed source PNG: {source}")
        dims = read_png_dimensions(source)
        prev_dims = scene_dims.setdefault(spec.scene, dims)
        if dims != prev_dims:
            raise ValueError(
                f"Dimension mismatch in scene {spec.scene}: expected {prev_dims}, got {dims} ({source})"
            )

        destination = output_dir / spec.scene / spec.output_name
        convert_png_to_webp(
            ffmpeg_bin=ffmpeg_bin,
            source=source,
            destination=destination,
            quality=quality,
        )
        written.append(destination)

    return written


def main() -> None:
    """CLI entrypoint for generating docs/assets/slider WebP pairs."""
    default_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=default_root)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Destination directory (default: <repo-root>/docs/assets/slider)",
    )
    parser.add_argument("--quality", type=int, default=92)
    parser.add_argument("--ffmpeg", type=str, default=None)
    args = parser.parse_args()

    repo_root = args.repo_root.resolve()
    output_dir = (args.output_dir or (repo_root / "docs" / "assets" / "slider")).resolve()
    written = prepare_slider_assets(
        repo_root=repo_root,
        output_dir=output_dir,
        quality=args.quality,
        ffmpeg_path=args.ffmpeg,
    )
    total_bytes = sum(path.stat().st_size for path in written)
    for path in written:
        rel = path.relative_to(repo_root).as_posix()
        size_kb = path.stat().st_size / 1024.0
        print(f"wrote {rel} ({size_kb:.1f} KB)")
    print(f"Generated {len(written)} WebP slider assets ({total_bytes / 1024.0:.1f} KB total).")


if __name__ == "__main__":
    main()
