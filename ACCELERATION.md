# Optional C++ and CUDA acceleration

The default `numpy` backend remains the canonical, portable reference implementation.
Acceleration is explicit and optional: selecting an unavailable backend raises an error
instead of silently changing algorithms.

| Backend | Installation | Intended benefit | Important limitation |
| --- | --- | --- | --- |
| `numpy` | Included by default | Reproducible baseline with optimized NumPy FFT | CPU execution |
| `native-cpp` | Build from this source checkout | C++17 embedding, GIL-free execution, rectangular radix-2/Bluestein FFT, and a native extension point | Not universally faster than NumPy, especially when reflection padding creates non-power-of-two dimensions |
| `cuda` | Install CuPy matching the local CUDA runtime | Keeps each TV/L1 iteration on the GPU and uses cuFFT for large images and repeated regional restoration | Requires an NVIDIA GPU, CUDA runtime, and compatible CuPy wheel |

## Build the optional C++ backend

The extension has no external FFT dependency. It uses a portable C++17 radix-2 FFT and
Bluestein's algorithm for arbitrary portrait, landscape, and odd-sized dimensions.

```sh
uv sync --group native
uv run --group native python tools/build_native.py
uv run python -c "from disparity_deblur import backend_status; print(backend_status())"
```

Run the pipeline explicitly:

```sh
uv run disparity-deblur \
  --blurred path/to/blurred.png \
  --noisy path/to/noisy.png \
  --output-dir output/native \
  --backend native-cpp
```

The extension uses float64 and is tested against the NumPy output on square, rectangular,
and odd-sized inputs. Small floating-point differences are expected. The portable backend
can outperform NumPy for favorable power-of-two FFT sizes, but reflection padding often
creates non-power-of-two dimensions where NumPy may remain faster. Measure the real target
images rather than assuming a speedup.

## Enable the CUDA backend

Install the CuPy package matching the machine's CUDA runtime. For CUDA 12, for example:

```sh
uv pip install cupy-cuda12x
uv run python -c "from disparity_deblur import backend_status; print(backend_status())"
```

Then select CUDA explicitly:

```sh
uv run disparity-deblur \
  --blurred path/to/blurred.png \
  --noisy path/to/noisy.png \
  --output-dir output/cuda \
  --backend cuda
```

The implementation transfers each unique regional restoration to the GPU, retains all
half-quadratic iterations and FFT operations there, and transfers the final result back
for normalized region merging. Benefits are most likely for large frames, multiple unique
regional PSFs, and repeated runs where CUDA initialization and FFT planning are amortized.
The first run should be treated as warm-up.

## Compare installed backends

Use the deterministic benchmark tool on the intended image dimensions and padding:

```sh
uv run --group native python tools/benchmark_backends.py \
  --height 512 \
  --width 768 \
  --kernel-size 17 \
  --beta-max 8 \
  --repeats 5
```

The JSON report includes median runtime and maximum absolute error relative to NumPy.
Do not publish a speedup claim without recording the CPU/GPU model, CUDA and CuPy versions,
image dimensions, PSF count, padding, warm-up policy, and repeat count.

## Measured Apple Silicon Reference (Apple M6)

Verified reference measurements are committed in
[`benchmarks/apple_silicon_m6.json`](benchmarks/apple_silicon_m6.json):

- **Measured UTC:** `2026-12-01T13:42:23Z`
- **Hardware & OS:** Apple M6 (`arm64`, 12 CPU cores, 24 GB RAM), macOS 27.0.1 (`26A434`)
- **Toolchain:** Apple clang version 21.0.0 (`clang-2100.3.34.2`), Python `3.11.17`,
  NumPy `2.4.6` (`pocketfft`, `float64`), SciPy `1.17.1`, OpenCV `4.13.0`
- **Methodology:** `time.perf_counter`; isolated kernels use seed `20260715` with
  1 warm-up + 5 timed repeats (median); end-to-end public scenes use 1 warm-up + 3 timed
  repeats (median) with each scene's committed `showcase/benchmark/<id>/run.json` HPO
  configuration.
- **CUDA (`cuda`, CuPy/cuFFT):** Not measured on this host (requires an NVIDIA GPU, CUDA
  runtime, and compatible CuPy wheel).
- **Metal:** Not implemented (this repository provides `numpy`, `native-cpp`, and optional
  `cuda` backends only).

### Isolated TV/L1 deconvolution kernels (`beta_max=8.0`, `data_weight=160.0`)

| Input (`H×W×C`) | Kernel & Padding | Effective FFT (`H×W`) | FFT Path | `numpy` median (s) | `native-cpp` median (s) | `native-cpp` vs `numpy` | `max_abs_error` vs `numpy` |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| `256×256×3` | `15×15`, pad `0` | `256×256` | Power-of-2 (radix-2) | `0.0302` | `0.0209` | **1.45× faster** | `2.20e-14` |
| `512×512×3` | `17×17`, pad `0` | `512×512` | Power-of-2 (radix-2) | `0.1600` | `0.0954` | **1.68× faster** | `5.00e-14` |
| `512×396×3` | `15×15`, default pad `14` | `540×424` | Non-pow2 (Bluestein) | `0.1454` | `0.4488` | `0.32×` (NumPy `3.09×` faster) | `3.55e-13` |
| `512×768×3` | `17×17`, default pad `16` | `544×800` | Non-pow2 (Bluestein) | `0.2790` | `0.9106` | `0.31×` (NumPy `3.26×` faster) | `5.30e-13` |

### End-to-end public scenes (Apple M6 vs committed 2026-07-15 baseline)

| Dataset | Size (`H×W`) & Padded FFT | Regions / Unique PSFs | Apple M6 `numpy` `process()` (s) | Apple M6 `native-cpp` `process()` (s) | Apple M6 `numpy` / `native-cpp` `run_pipeline()` (s) | `deconvolved` `max_abs_error` (`uint8` diff) | Committed 2026-07-15 Baseline `numpy` `process()` (s, hw unrecorded) |
| --- | --- | :---: | ---: | ---: | ---: | ---: | ---: |
| `gopro-flower` | `216×384` → `244×412` | 1 / 1 | `0.257` | `0.312` (`0.82×`) | `0.288` / `0.341` | `1.24e-13` (`0`) | `0.583` |
| `01_df2_object_motion` | `512×512` → `540×540` | 2 / 2 | `0.990` | `2.287` (`0.43×`) | `1.104` / `2.363` | `2.00e-13` (`0`) | `2.447` |
| `02_building_low_light` | `396×512` → `424×540` | 1 / 1 | `0.423` | `0.772` (`0.55×`) | `0.463` / `0.823` | `1.38e-13` (`0`) | `0.948` |
| `05_new1_parking` | `512×512` → `540×540` | 4 / 1 | `0.906` | `1.568` (`0.58×`) | `0.987` / `1.681` | `2.94e-13` (`0`) | `2.102` |

These numbers confirm both sides of the portable C++17 tradeoff empirically:

1. **Power-of-two unpadded FFTs favor `native-cpp`.** When the effective FFT grid is a power
   of two (`256×256` or `512×512` with `boundary_padding=0`), the zero-dependency C++17
   radix-2 Cooley–Tukey FFT runs **1.45×–1.68× faster** than NumPy `pocketfft` while
   staying within `<= 5.00e-14` float64 `max_abs_error`.
2. **Reflection-padded rectangular and real-scene FFTs favor `numpy`.** Default reflection
   padding (`kernel_size - 1` per side) pushes even `512×512` frames to non-power-of-two
   FFT shapes (`540×540`, `540×424`, `544×800`, `244×412`). Because `native-cpp` uses
   Bluestein's algorithm on non-power-of-two axes whereas NumPy's `pocketfft` uses
   mixed-radix factorization, `numpy` runs **3.09×–3.26× faster** on the padded rectangular
   kernels and **1.21×–2.31× faster** across the four end-to-end public scenes (`process()`).
   All four scenes retain bit-identical `uint8` restored PNGs (`restored_png_max_uint8_diff = 0`,
   with float64 `restored_max_abs_error` of `0.0` on three scenes and `1.46e-11` on
   `02_building_low_light`). Choose `native-cpp` for C++17 embedding, GIL-free execution, or
   unpadded power-of-two workloads; keep `numpy` as the canonical default for reflection-padded
   CPU pipelines.

## Reproducibility policy

- Public benchmark artifacts continue to use `backend: numpy` unless a manifest explicitly
  records another backend.
- Optional backends do not change registration, segmentation, PSF estimation, region
  masks, or normalized feather merging.
- CUDA availability is checked before processing; there is no automatic fallback.
- CI builds and runs numerical parity tests for the C++ backend. The CuPy algorithm contract
  is tested without requiring a GPU; actual CUDA performance must be validated on the
  target NVIDIA system.
