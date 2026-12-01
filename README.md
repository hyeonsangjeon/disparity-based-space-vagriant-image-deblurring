# Disparity-based Space-Variant Image Deblurring

**2013 Elsevier journal paper (14 citations) reconstructed in 2026 as a zero-hallucination, deterministic Python + C++17/CUDA space-variant image deblurring pipeline.**

> **[Interactive Before/After Slider & Magnifying Loupe →](https://hyeonsangjeon.github.io/disparity-based-space-vagriant-image-deblurring/)**
> Drag the split divider, switch image pairs (`Blurred`, `Noisy Aux`, `Restored`, `Ground Truth`), and zoom `2×`–`4×` with the synchronized dual loupe to inspect zero-hallucination text recovery (`"33 / B2"`, `"여기는 3층입니다"`, `"TRIMBACH"`, `"Heineken"`) and the 9-stage living-room walkthrough.

![CLI to deterministic restoration demo](docs/assets/demo-cli-restore.gif)

## Project status

This repository preserves three distinct records:

* **Published 2013 paper.** Changsoo Je, Hyeon Sang Jeon, Chang-Hwan Son, and Hyung-Min Park, *Disparity-based space-variant image deblurring*, *Signal Processing: Image Communication*, 28(7), 792–808 (2013), [doi:10.1016/j.image.2013.04.005](https://doi.org/10.1016/j.image.2013.04.005). The original paper remains available at [Disparity_Based_Space_Variant_Image_Deblurring.pdf](Disparity_Based_Space_Variant_Image_Deblurring.pdf).
* **Historical 2009–2011 figures and evidence.** The figures below are retained at their original `readme_pic/` paths as historical research evidence. They are not a newly generated benchmark.
* **2026 modern reference reconstruction.** `src/disparity_deblur` is a clean, reproducible reference implementation inspired by the paper. It is **not** the exact deleted original implementation and is not bit-identical to historical outputs.

## 2013 paper record · 2026 reference reconstruction

| 2013 paper record | 2026 reference reconstruction |
| --- | --- |
| Blurred/noisy capture pair → Harris/LK disparity → color graph-cut over-segmentation → adjacent disparity-region merge → regional gradient-domain Tikhonov PSF → kurtosis validation/replacement → L1/FFT regional restoration → region merge. | Deterministic Python reconstruction with RANSAC homography, graph-cut/disparity-median merge, regional Tikhonov kernels, TV/L1 FFT deconvolution, normalized feather blending, and optional guided noisy-detail fusion. |

The reconstruction maps these stages visibly in the featured Mat3 walkthrough below. Guided noisy-detail fusion is a 2026 reconstruction enhancement; it is not claimed as part of the deleted 2013 implementation and outputs are not bit-identical to historical results.

## Deterministic Physics-Based vs Generative Diffusion Deblurring (0-Hallucination Tradeoffs)

Disparity-guided deconvolution reconstructs only frequencies physically supported by the paired blurred and noisy captures instead of synthesizing plausible high-frequency priors from a trained network:

| Architectural dimension | Disparity-Guided Physics (this reconstruction) | Generative Diffusion / Learned Priors |
| --- | --- | --- |
| **Determinism** | Deterministic for fixed inputs and config on the canonical `numpy` backend; identical runs reproduce identical pixels. | Stochastic sampling unless seed, scheduler, and runtime stack are strictly locked; minor drift across backends/GPUs. |
| **Text / signage hallucination risk** | Zero semantic hallucination — recovers only signal present in the capture pair (e.g., `"33 / B2"`, `"여기는 3층입니다"`, `"TRIMBACH"`, `"Heineken"`). | Can fabricate readable but factually wrong letters, digits, or micro-textures when heavy blur erases high frequencies. |
| **Model weights size** | **0 MB** trained weights — pure algorithmic pipeline (NumPy/SciPy/OpenCV with optional C++17 or CuPy/cuFFT deconvolution). | Hundreds of MB to multi-GB pretrained weights plus deep-learning framework runtime dependencies. |
| **Hardware requirement** | Runs on commodity CPUs (`0.257`–`0.990 s` in-memory `process()` on Apple M6 for the 4 public scenes); optional C++17 or CUDA acceleration without requiring a GPU. | Typically requires a dedicated GPU with substantial VRAM for multi-step iterative denoising inference. |
| **Input requirement** | Dual-frame capture: one long-exposure blurred frame plus one short-exposure noisy auxiliary frame. | Single-frame blurred photograph without a paired short-exposure capture. |
| **Primary failure modes** | Deconvolution ringing near sharp step edges, disparity/PSF boundary errors, and fast independent object motion (disclosed via artifact metrics and optional confidence-guided blending). | Invented glyphs or textures, over-smoothed detail, and domain shift on unfamiliar optics or severe low-light noise. |

## Quickstart

Python 3.11+ and [uv](https://docs.astral.sh/uv/) are required.

```sh
uv sync
uv run disparity-deblur \
  --blurred benchmarks/public-assets/gopro-flower/blurred.png \
  --noisy benchmarks/public-assets/gopro-flower/noisy.png \
  --output-dir output/gopro-flower
```

Portrait, landscape, and odd-sized raster images keep their native aspect ratio. RGB24
RAW inputs likewise use independent `--width` and `--height` values. The PSF itself
remains square by definition, while registration, segmentation, rectangular patch
selection, FFT restoration, feather merging, artifacts, and benchmark thumbnails all
track image height and width separately.

The default NumPy implementation is canonical. Optional `native-cpp` and `cuda`
deconvolution backends are documented in
[`ACCELERATION.md`](ACCELERATION.md), including installation, honest performance
tradeoffs, numerical-parity checks, and reproducible benchmark commands.

Reproduce the public manifest-driven showcase in a separate output directory:

```sh
uv run disparity-deblur-benchmark \
  --manifest benchmarks/manifests/public.json \
  --dataset-root benchmarks/public-assets \
  --output-dir output/showcase
```

## Measured Performance Benchmarks

Two distinct timing records are kept strictly separate below:

* **Newly measured Apple M6 timings** ([`benchmarks/apple_silicon_m6.json`](benchmarks/apple_silicon_m6.json), measured `2026-12-01`): Apple M6 (`arm64`, 12-core CPU, 24 GB RAM), macOS 27.0.1 (`26A434`), Apple Clang 21.0.0 (`clang-2100.3.34.2`), Python 3.11.17, NumPy 2.4.6 (`pocketfft`, `float64`), SciPy 1.17.1, OpenCV 4.13.0, timed with `time.perf_counter`.
* **Committed 2026-07-15 baseline** ([`showcase/benchmark/SUMMARY.md`](showcase/benchmark/SUMMARY.md), [`showcase/benchmark/benchmark.json`](showcase/benchmark/benchmark.json)): single-run in-memory `DisparityDeblurPipeline.process()` on the canonical `numpy` backend recorded on an unrecorded host.
* **CUDA (`cuda`, CuPy/cuFFT):** Not measured on this host (requires NVIDIA GPU, CUDA runtime, and compatible CuPy wheel).
* **Metal:** Not implemented (repository provides `numpy`, `native-cpp`, and optional `cuda` backends only).

### Table 1 · End-to-End Public Scene Timings (Apple M6 vs Committed 2026-07-15 Baseline)

In-memory `DisparityDeblurPipeline.process()` timings are apples-to-apples with the committed 2026-07-15 baseline (Apple M6 values are medians of 3 timed repeats after 1 warm-up using each scene's committed HPO configuration).

| Dataset | Size (`H×W`) & Padded FFT (`H×W`) | Regions / Unique PSFs | Apple M6 `numpy` `process()` (s) | Apple M6 `native-cpp` `process()` (s) | Apple M6 `native-cpp` vs `numpy` | Apple M6 `deconvolved` `max_abs_error` (`uint8` diff) | Committed 2026-07-15 Baseline `numpy` (s, hw unrecorded) |
| --- | --- | :---: | ---: | ---: | ---: | ---: | ---: |
| `gopro-flower` | `216×384` → `244×412` (non-pow2) | 1 / 1 | `0.257` | `0.312` | `0.82×` | `1.24e-13` (`0`) | `0.583` |
| `01_df2_object_motion` | `512×512` → `540×540` (non-pow2) | 2 / 2 | `0.990` | `2.287` | `0.43×` | `2.00e-13` (`0`) | `2.447` |
| `02_building_low_light` | `396×512` → `424×540` (non-pow2) | 1 / 1 | `0.423` | `0.772` | `0.55×` | `1.38e-13` (`0`) | `0.948` |
| `05_new1_parking` | `512×512` → `540×540` (non-pow2) | 4 / 1 | `0.906` | `1.568` | `0.58×` | `2.94e-13` (`0`) | `2.102` |

* Full end-to-end `run_pipeline()` medians on Apple M6 (including PNG load, restoration, and artifact export): `gopro-flower` `0.288 s` (`numpy`) vs `0.341 s` (`native-cpp`, `0.85×`); `01_df2_object_motion` `1.104 s` vs `2.363 s` (`0.47×`); `02_building_low_light` `0.463 s` vs `0.823 s` (`0.56×`); `05_new1_parking` `0.987 s` vs `1.681 s` (`0.59×`).
* Numerical parity: `restored_png_max_uint8_diff = 0` across all four scenes between `numpy`, `native-cpp`, and the committed showcase PNGs (float64 `restored_max_abs_error` is `0.0` on three scenes and `1.46e-11` on `02_building_low_light`).
* Why `numpy` leads on all four real scenes: default reflection padding (`kernel_size - 1 = 14 px` per side) produces non-power-of-two FFT sizes (`540×540`, `424×540`, `244×412`) where the zero-dependency C++17 extension switches to Bluestein's algorithm while NumPy's `pocketfft` exploits mixed-radix factorization.

### Table 2 · Isolated TV/L1 Deconvolution Kernel Timings on Apple M6

Deterministic synthetic benchmark (`beta_max=8.0`, `data_weight=160.0`, seed `20260715`, median of 5 repeats after 1 warm-up, `float64`).

| Input (`H×W×C`) | Kernel & Padding | Effective FFT (`H×W`) | FFT Path | Apple M6 `numpy` (s) | Apple M6 `native-cpp` (s) | `native-cpp` vs `numpy` | `max_abs_error` vs `numpy` |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| `256×256×3` | `15×15`, pad `0` | `256×256` | Power-of-2 (radix-2) | `0.0302` | `0.0209` | **1.45× faster** | `2.20e-14` |
| `512×512×3` | `17×17`, pad `0` | `512×512` | Power-of-2 (radix-2) | `0.1600` | `0.0954` | **1.68× faster** | `5.00e-14` |
| `512×396×3` | `15×15`, default pad `14` | `540×424` | Non-pow2 (Bluestein) | `0.1454` | `0.4488` | `0.32×` (NumPy `3.09×` faster) | `3.55e-13` |
| `512×768×3` | `17×17`, default pad `16` | `544×800` | Non-pow2 (Bluestein) | `0.2790` | `0.9106` | `0.31×` (NumPy `3.26×` faster) | `5.30e-13` |

`cuda` (CuPy/cuFFT) is **not measured on this host (requires NVIDIA GPU)** and `metal` is **not implemented**. See [`ACCELERATION.md`](ACCELERATION.md) for C++17 build instructions, CUDA setup, and benchmark CLI usage.

## Featured living-room restoration walkthrough

The authorized Mat3 living-room scene is a step-by-step record of the modern reconstruction:
blurred and noisy inputs, RANSAC registration, feature/disparity vectors, graph-cut
regions, disparity-merged regions, regional kernels, deconvolution, and the selected
HPO final restoration. Web-sized intermediates, checksums, and selected HPO settings are
in [`benchmarks/public-assets/mat3-living-room/walkthrough.json`](benchmarks/public-assets/mat3-living-room/walkthrough.json);
the visual walkthrough is on the [project site](https://hyeonsangjeon.github.io/disparity-based-space-vagriant-image-deblurring/).

Mat3 has no clean ground truth. Its selected final proxy score is **0.874256** and proxy
SSIM is **0.919059**, measured against the registered, non-local-means-denoised noisy
auxiliary; these are not PSNR claims. The selected HPO uses 12 color labels, disparity
threshold 1.0, 17px kernels, 192px patches, Tikhonov 0.001, data weight 60, beta 8,
feather sigma 12, unsharp amount 0.3, and guided detail-fusion amount 0.5.

## Reproducibility and public benchmark gallery

The committed public showcase was generated from `benchmarks/manifests/public.json`; its `benchmark.json` records relative asset paths, checksums, selected HPO configuration, input processing, and metrics without recording local dataset paths. Comparisons are ordered **blurred + noisy -> restored -> reference**. Honest disclosures kept inline with every scene:

* **DF2 object motion (`01_df2_object_motion`):** explicitly uses a deterministic `σ=0.02` noise-amplified auxiliary while preserving the historical original.
* **Parking (`05_new1_parking`):** uses a disclosed **35% regional restoration + up to 65% confidence-guided, denoised noisy-structure blend** (`noisy_structure_blend=0.65`) to suppress ringing around severe parallax edges.
* **GoPro Flower (`gopro-flower`):** reference-backed blurred input sits at **28.331 dB PSNR / 0.9319 SSIM**, while the restored output scores **25.370 dB PSNR (`25.3705`) / 0.8816 SSIM** (`0.694603` full-resolution objective) because GoPro frame-averaged blur differs from a clean dual-exposure PSF and TV/L1 edge sharpening introduces slight ringing and centroid offset that L2 PSNR penalizes.

| Public dataset | Metric type | Blurred PSNR | Restored PSNR | Restored SSIM | Objective (full-resolution) |
| --- | --- | ---: | ---: | ---: | ---: |
| Hyeon Sang Jeon historical: object motion | no-reference proxy | N/A | N/A | N/A | 0.632649 |
| Hyeon Sang Jeon historical: low-light building | no-reference proxy | N/A | N/A | N/A | 0.640904 |
| Hyeon Sang Jeon historical: parking | no-reference proxy | N/A | N/A | N/A | 0.707996 |
| External GoPro-derived benchmark | reference-backed | 28.331 | 25.370 | 0.8816 | 0.694603 |

See [showcase/benchmark/SUMMARY.md](showcase/benchmark/SUMMARY.md), [showcase/benchmark/benchmark.json](showcase/benchmark/benchmark.json), and the framework-free [GitHub Pages site](https://hyeonsangjeon.github.io/disparity-based-space-vagriant-image-deblurring/) for the complete public gallery. These results are reference-reconstruction measurements, not claims about the deleted historical code.

<details open>
<summary><strong>Optional historical article · Block-boundary blending (2011)</strong></summary>

The 2011 IPIU poster **“다중영상을 이용한 블록기반 디블러링 알고리즘에서 효율적
경계면 결함제거방법”** lists **Hyeon Sang Jeon first**, followed by Chang-Hwan Son
and Hyung-Min Park. It documents the implementation path that preceded the journal's
disparity-defined regions:

1. split the blurred/noisy pair into overlapping 256 or 512 pixel FFT blocks;
2. linearly condition a PSF-width boundary band to reduce periodic-boundary ringing;
3. restore each block with its estimated PSF;
4. discard the conditioned-only pixels with a PSF-half-width dead zone;
5. multiply horizontal and vertical 1D ramps into 2D corner masks; and
6. combine four corner, four edge, and one interior mask with normalized overlap-add.

![Historical block-boundary restoration flow](docs/assets/historical-block-mask-flow.svg)

The recovered C++ preserves the same lineage in
`BoundaryEdgeSmoothing_LinerInterpolation`, the nine block-position masks, and
weighted `BlockSumImage` accumulation. This is a historical implementation record,
not a claim that the 2026 reference reconstruction is the deleted original. The
modern pipeline uses normalized feather blending to generalize the same merge
principle to disparity-defined content regions.

</details>

## Data and licenses

Code is MIT licensed. Historical photographs are © Hyeon Sang Jeon, all rights
reserved. The external GoPro-derived benchmark
is CC BY 4.0; detailed attribution is in [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md) and
[ATTRIBUTION.json](benchmarks/ATTRIBUTION.json). Cite the reconstruction via
[CITATION.cff](CITATION.cff) and the historical work via the [paper
PDF](Disparity_Based_Space_Variant_Image_Deblurring.pdf).

The gallery contains web-sized PNG inputs and generated WebP comparisons only;
RAW captures are not distributed.

## Citation

Use [CITATION.cff](CITATION.cff) to cite this software reconstruction. For the historical work, cite the preserved [2013 paper PDF](Disparity_Based_Space_Variant_Image_Deblurring.pdf).

## Abstract 
![2013 paper visual abstract](readme_pic/Abstract.png)

Obtaining a good-quality image requires exposure to light for an appropriate amount of time. If there is camera or object motion
during the exposure time, the image is blurred. To remove the blur, some recent image deblurring methods effectively estimate
a point spread function (PSF) by acquiring a noisy image additionally, and restore a clear latent image with the PSF. Since the
groundtruth PSF varies with the location, a blockwise approach for PSF estimation has been proposed. However, the block to
estimate a PSF is a straightly demarcated rectangle which is generally different from the shape of an actual region where the PSF
can be properly assumed constant. We utilize the fact that a PSF is substantially related to the local disparity between two views.
This paper presents a disparity-based method of space-variant image deblurring which employs disparity information in image
segmentation, and estimates a PSF, and restores a latent image for each region. The segmentation method firstly over-segments a
blurred image into sufficiently many regions based on color, and then merges adjacent regions with similar disparities. Experimental
results show the effectiveness of the proposed method.
- Keywords: Image deblurring, space-variant deblurring, disparity, segmentation, point spread function, deconvolution
## Contents
1. Blur modeling in convolution-based images
2. Introduction and problem of existing deblurring method using multiple images
- &nbsp; Spatial invariant de-blurring method using multiple images
- &nbsp; Block-based spatial variable debloring method using multiple images
3. Proposed spatially variable deblurring algorithm based on disparity-based Image segmentation using multi-image
- &nbsp; image segmentation method using multiple images
- &nbsp; PSF(Point Spread Function) estimation method by disparity using multiple images
- &nbsp; image restoration method by disparity of space variant using multiple images
4. Algorithm result and comparison with existing method
5. Conclusion
---------------------------------------

## Citation count: 14 [(as of 2026-07-16)](https://scholar.google.co.kr/scholar?um=1&ie=UTF-8&lr&cites=5448354229558601854)
  
### Blur modeling in convolution-based images
The blurred image is modeled as a linear combination of PSF, which is the trajectory of camera shake and sharp image.
![screenshot](readme_pic/Blurred_model_of_convolution-based_images.png)

Blind deconvolution is illposed problem
* The problem of general image blurring should be estimated by PSF and latent image.
* The problem with image restoration is that there is not enough information compared to the solution of the function.
![screenshot](readme_pic/The_necessity_of_a_method_of_deblurring_using_multiple_images_in_a_camera.png)

---------------------------------------
### Introduction to existing methods

##### General Method to Eliminate Space Invariant Blur using Multiple Images
Assuming that the edge distribution of the noise image is similar to the edge distribution of the clear image, PSF estimate.

It is assumed that the blurring of the image is independent of the spatial position or the amount of movement of the subject and causes the same blurring.  
![screenshot](readme_pic/General_Method_In_space_invariant.png)

##### Issue of Space Invariant Deblurring Method
The blurred of a typical real image differs spatially in the amount of blur.
PSF estimated from the whole image can not guarantee a stable result when the image is restored because different spreading degree according to the space is not considered.
![screenshot](readme_pic/Issue_of_Space_Invariant_Deblurring.png)




#### Block-based Spatial Variability Deblurring Method Using Multiple Images
Assuming that the blurring of the image depends on the spatial location to object.
Segmentation of blurred image by block, PSF estimation and image restoration by each region[2].

![screenshot](readme_pic/block_based_deblurring.png)

Stable PSF estimation is impossible in the case of a block including a content including a sudden change in the amount of motion of the subject.
The PSF estimation and substitution method considering only the entropy of the neighboring block [2] does not consider the amount of blurring according to the amount of movement of the subject.

![screenshot](readme_pic/block_based_deblurring_psf.png)

---------------------------------------
### Proposed Image Deblurring Method
Image Segmentation Space Variable Algorithm Based on the Motion Amount of Images.
![screenshot](readme_pic/Proposed_deblurring_diagram.png)



#### Disparity-Based Image Segmentation
The distances to the moving distance of the acquisition time difference between the blurred image and the noise image are calculated. 

![screenshot](readme_pic/Harris_corner_calculattion_disparity.png)

The disparity distance result of feature point of blurred image and noise image.
Movement amount differs depending on the position of the subject in the image.
![screenshot](readme_pic/Disparity_distance_result.png)

Approximate content-based initial segmentation using graph cut method [4].
![screenshot](readme_pic/Init_segmentation_graph_cut.png)

Then, Assigning the feature points corresponding to the initial partition using the graph cut to each area.
![screenshot](readme_pic/graph_cut_feature_point_distribution.png)

Compute the median of the disparity distance of minutiae by partition and then substitute the median value of the partition value. 
![screenshot](readme_pic/Split_value_replaced_median_disparity_distance.png)

Merge division value in error by setting error of substituted disparity distance.
![screenshot](readme_pic/Merge_division_value.png)

---------------------------------------
### Proposed Regional PSF Estimation 
Estimation of PSF considering the amount of spatial variable spreading by segment depth according to image depth.
* Estimation method used by Tikhonov method [1].
  * PSF estimation uses x and y differential images of the segmented region.
![screenshot](readme_pic/PSF_Estimation.png)

In the masked partial differential image, the block with the largest absolute value of the edge is scanned and the PSF is estimated.
![screenshot](readme_pic/Block_Scanning_PSF_Estimation.png)

PSF estimation result of segmented edge image by contents
![screenshot](readme_pic/Estimated_PSF.png)


Partial images with relatively coarse-grained distributions filter the PSF below a certain threadhold by the distribution of PSF using kurtosis and replace with the PSF of the most similar depth information. 
The general PSF has a very high kurtosis distribution and the kurtosis of PSFs that fail to estimate is relatively low.
* Kurtosis low threshold=20 / high threshold=300
![screenshot](readme_pic/Kurtosis_filter.png)


 ---------------------------------------

## Image Reconstruction method by disparity area
Merge by partition after reconstruction of each segment image using hyper-Laplacian method.
In this section, we describe image reconstruction using the blurred image
and the estimated regional PSFs. We first restore a latent image of each
segmented region by performing deconvolution of each region of the blurred
image with the corresponding PSF, and then merge all the reconstructed regions
into one (see Fig. 1). For each regional image reconstruction, we use an
FFT-based method of hyper-Laplacian regularization (p(x) ∝ exp (−k|x|^α)
where 0 < α ≤ 1) [14], and we choose L1 regularization (α = 1).
![screenshot](readme_pic/Image_Restoration_hyper_laplacian.png)

The above FFT-based deblurring is fast, and the use of L1 norm for regularization
preserves strong edges.
Performing deconvolution of an extremely smooth region with the estimated
PSF may cause undesirable artifact without apparent enhancement.
Protecting such smooth regions have been investigated in [32, 33] for image
restoration and sharpening, respectively.


---------------------------------------
## Experimental Results
We have used a DSLR camera (Nikon D7000) and two compact digital cameras (Samsung VLUU ST5000 and Canon Digital IXUS 110 IS) to capture real images.


### Results for artificially generated images
We made an artificial blurred image from a fairly-captured input image of
1365×1024 resolution (with exposure time of 1/50 second, relative aperture
of f/9, and ISO 1600 from Nikon D7000) and spatially-different artificial blurkernels.

![screenshot](readme_pic/Artificially_generated_images.png)

PSF estimate result(block size 33x33)
![screenshot](readme_pic/PSF_estimate_result.png)

The proposed method reduces the ringing artifact per spatial and improves the sharpness of the edge compared to the spatial invariant restoration method
![screenshot](readme_pic/Image_Restoration_result.png)

PSNR for each RGB channel of restored image
![screenshot](readme_pic/PSNR.png)

Restoration result of patch according to distance
![screenshot](readme_pic/Restoration_of_Patch.png)


### Results for captured real images
We have captured a pair of images whose resolution is 1365×1024: a
blurred image under long exposure and low ISO and a noisy image under
short exposure and high ISO. They are sequentially captured under a usual
hand tremor in the bracketing mode of the camera. Figure 10 shows the pair
of blurred image and registered version of noisy image. Their exposure times,
f-numbers, and ISO settings are shown in Table 2 (row of three objects).
![screenshot](readme_pic/Result_Real_image.png)

![screenshot](readme_pic/Reult_Restoration.png)

![screenshot](readme_pic/Reult_Restoration_Compared.png)

![screenshot](readme_pic/Reult_Restoration_Compared_Patch.png)


## Conclusion
We presented a disparity-based deblurring algorithm using a pair of noisy
and blurred images. Our algorithm adequately segments the image into regions
by initial graph-cut over-segmentation based on color, and disparity-based
merging. For each region a PSF is estimated, and a regional latent
image is restored. Finally the restored regional images are merged into a latent image. 
The experimental results of artificial and real sets of blurred and 
noisy images have shown that our algorithm attains better qualities than
the two existing distinguished methods. The proposed method is particularly 
useful for images with high variation of disparity.

* The disparity distance between actual images is different depending on the distance between the camera and the subject or the movement of the internal subject.
* When dividing by disparity, it is possible to divide by the accurate content considering the movement of the object by using the image segmentation and merging method based on the moving amount of the proposed multiple images.
* Possible to estimate the blurring of the image based on the amount of motion using the proposed efficient partition. 
* Compared to the conventional method, it can correct the defective ringing artifacts and obtain clear images by using exact PSF for each region of image. 


## Reference
- `[1].` L. Yuan, J. Sun, L. Quan, and H. Shum, “Image Deblurring with Blurred/Noisy Image Pairs,” ACM Trans. on 	Graphics, vol. 26, no. 3, pp. 1-10, Aug. 2007.
- `[2].` M. Sorel and F. Sroubek, “Space-variant deblurring using one blurred and one underexposed image,” 16th  IEEE 	International Conference on Image Processing, pp. 157-160, 2009.
- `[3].` B. D. Lucas and T. Kanade, “An iterative image registration technique with an application to stereo vision”, in 	Proc. 7t h IJCAI, Vancower, B. B., Canada, pp. 674-679, 1981.
- `[4].` Y.Boykov and V.Kolmogorov, “An experimental comparision of min-cut/max-flow algorithms for 	energy minim- 	ization in vision,” IEEE Transactions on Pattern Analysis and Machine Intelligence, vol. 26, no. 9, pp. 	1124-1137, 2004. 
- `[5].` D. Krishnan and R. Fergus, "Fast image deconvolution using hyper-Laplacian priors,” Neural  Information Proc- 	essing Systems, vol. 22, pp.1-9, 2009.
- ...
- `[14].`D. Krishnan, R. Fergus, Fast image deconvolution using hyper-Laplacian priors, in: Proc. Neural Inf. Process. Syst., pp. 1033–1041.
- ...
- `[32].`C. Wang, Z. Liu, Total variation for image restoration with smooth area protection, J. Signal Process. Syst. 61 (2010) 271–277.
- `[33].`A. Polesel, G. Ramponi, V. Mathews, Image enhancement via adaptive unsharp masking, Image Processing, IEEE Transactions on 9 (2000) 505–510.
