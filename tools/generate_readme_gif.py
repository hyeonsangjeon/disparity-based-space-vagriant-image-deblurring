"""Generate a lightweight, deterministic README showcase GIF for disparity-deblur.

Produces docs/assets/demo-cli-restore.gif (720x405, <=60 frames, <=2 MB) using:
- Real measured Apple M6 runtimes read directly from benchmarks/apple_silicon_m6.json
- Real committed blurred/restored showcase images (05_new1_parking, 02_building_low_light)
- Crisp TrueType typography rendered via ffmpeg drawtext into RGBA buffers (zero temp files)
- Two-pass ffmpeg palettegen/paletteuse encoding via stdin pipe (zero intermediate video files)
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import shutil
import struct
import subprocess
from typing import Iterable

import cv2
import numpy as np


WIDTH = 720
HEIGHT = 405
FPS = 4.0  # Exact 25 centiseconds (250 ms) per frame in GIF89a

# Chrome performance & media guardrails
MAX_WIDTH = 720
MAX_FRAMES = 60
MAX_BYTES = 2 * 1024 * 1024  # 2,097,152 bytes

# Visual design tokens (aligned with docs/styles.css)
BG_DARK = (16, 21, 28)          # #10151c
BG_DEEP = (12, 17, 23)          # #0c1117
BG_HEADER = (20, 27, 36)        # #141b24
CARD_BG = (22, 30, 40)          # #161e28
CARD_BORDER = (42, 58, 75)      # #2a3a4b
CARD_BORDER_HI = (53, 81, 101)  # #355165
TERM_BG = (16, 22, 31)          # #10161f
TERM_BAR = (24, 34, 47)         # #18222f
EMERALD_BG = (18, 39, 33)       # #122721
EMERALD_BORDER = (45, 99, 80)   # #2d6350
AMBER_BG = (29, 26, 28)         # #1d1a1c
AMBER_BORDER = (82, 58, 52)     # #523a34

MINT = (104, 214, 165)          # #68d6a5
CYAN = (92, 225, 230)           # #5ce1e6
BLUE = (142, 185, 255)          # #8eb9ff
AMBER = (245, 158, 108)         # #f59e6c
TEXT_PRI = (237, 243, 250)      # #edf3fa
TEXT_SEC = (192, 204, 218)      # #c0ccda
TEXT_MUTED = (127, 147, 168)    # #7f93a8


@dataclass(frozen=True)
class TextSpec:
    """Declarative text overlay entry rendered by ffmpeg drawtext."""

    text: str
    x: int
    y: int
    size: int
    color: str  # 0xRRGGBBAA
    font: str = "sans_reg"
    align: str = "left"  # left | center | right
    box_x0: int = 0
    box_w: int = WIDTH


@dataclass(frozen=True)
class SceneMetrics:
    """Real measured Apple M6 metrics extracted from benchmarks/apple_silicon_m6.json."""

    host_chip: str
    host_arch: str
    host_cores: int
    scene_id: str
    width: int
    height: int
    regions_count: int
    kernel_size: int
    numpy_e2e_s: float
    numpy_core_s: float
    cpp_e2e_s: float
    cpp_core_s: float
    max_abs_err: float
    max_uint8_diff: int
    objective: float


@dataclass(frozen=True)
class GifStats:
    """Metadata parsed directly from the encoded GIF89a bitstream."""

    width: int
    height: int
    frame_count: int
    duration_seconds: float
    file_bytes: int


def resolve_ffmpeg(explicit_path: str | None = None) -> str:
    """Locate ffmpeg executable."""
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


def resolve_fonts() -> dict[str, str]:
    """Resolve crisp system TrueType/OpenType fonts across macOS and Linux."""
    candidates: dict[str, tuple[str, ...]] = {
        "sans_bold": (
            "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
            "/System/Library/Fonts/Helvetica.ttc",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        ),
        "sans_reg": (
            "/System/Library/Fonts/Supplemental/Arial.ttf",
            "/System/Library/Fonts/HelveticaNeue.ttc",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        ),
        "mono": (
            "/System/Library/Fonts/Menlo.ttc",
            "/System/Library/Fonts/SFNSMono.ttf",
            "/System/Library/Fonts/Monaco.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
        ),
    }
    resolved: dict[str, str] = {}
    for key, paths in candidates.items():
        for path in paths:
            if Path(path).is_file():
                resolved[key] = path
                break
        if key not in resolved:
            raise FileNotFoundError(f"No suitable font file found for '{key}'")
    return resolved


def load_benchmark_metrics(benchmark_path: Path, scene_id: str) -> SceneMetrics:
    """Read real measured Apple Silicon metrics from benchmarks/apple_silicon_m6.json."""
    data = json.loads(benchmark_path.read_text(encoding="utf-8"))
    host = data["host"]

    pipeline_entry = None
    for entry in data["pipeline_benchmarks"]:
        if entry["id"] == scene_id:
            pipeline_entry = entry
            break
    if pipeline_entry is None:
        raise KeyError(f"Scene '{scene_id}' not found in {benchmark_path}")

    objective = 0.0
    baseline = data.get("committed_baseline_2026_07_15", {})
    for entry in baseline.get("datasets", []):
        if entry["id"] == scene_id:
            objective = float(entry["metrics"]["objective"])
            break

    shape = pipeline_entry["shape"]
    proc = pipeline_entry["process"]["backends"]
    e2e = pipeline_entry["run_pipeline"]["backends"]
    parity = pipeline_entry["parity"]

    return SceneMetrics(
        host_chip=str(host["chip"]),
        host_arch=str(host["architecture"]),
        host_cores=int(host["cpu_cores"]),
        scene_id=scene_id,
        height=int(shape[0]),
        width=int(shape[1]),
        regions_count=int(pipeline_entry["regions_count"]),
        kernel_size=int(pipeline_entry["kernel_size"]),
        numpy_e2e_s=float(e2e["numpy"]["median_seconds"]),
        numpy_core_s=float(proc["numpy"]["median_seconds"]),
        cpp_e2e_s=float(e2e["native-cpp"]["median_seconds"]),
        cpp_core_s=float(proc["native-cpp"]["median_seconds"]),
        max_abs_err=float(parity["deconvolved_max_abs_error_vs_numpy"]),
        max_uint8_diff=int(parity["restored_png_max_uint8_diff_vs_numpy"]),
        objective=objective,
    )


def load_rgb_image(path: Path) -> np.ndarray:
    """Load an image file as an RGB uint8 NumPy array."""
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Could not load image: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def escape_drawtext(value: str) -> str:
    """Escape literal text for ffmpeg drawtext filter arguments (inside single quotes)."""
    # Inside ffmpeg filtergraph single quotes, \\ renders a single literal backslash and \: renders a colon.
    escaped = value.replace("\\", "\\\\")
    escaped = escaped.replace(":", "\\:")
    escaped = escaped.replace("'", "\\\\'")
    return escaped


def render_text_layer(
    ffmpeg_bin: str,
    fonts: dict[str, str],
    width: int,
    height: int,
    specs: Iterable[TextSpec],
) -> np.ndarray:
    """Render multiple crisp TrueType text items onto a transparent RGBA array via ffmpeg."""
    filters: list[str] = []
    for spec in specs:
        fontfile = fonts[spec.font]
        text_escaped = escape_drawtext(spec.text)
        if spec.align == "center":
            x_expr = f"{spec.box_x0}+({spec.box_w}-text_w)/2"
        elif spec.align == "right":
            x_expr = f"{spec.x}-text_w"
        else:
            x_expr = str(spec.x)
        filters.append(
            f"drawtext=fontfile='{fontfile}':text='{text_escaped}'"
            f":x={x_expr}:y={spec.y}:fontsize={spec.size}"
            f":fontcolor={spec.color}:expansion=none"
        )
    if not filters:
        return np.zeros((height, width, 4), dtype=np.uint8)

    cmd = [
        ffmpeg_bin,
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "lavfi",
        "-i",
        f"color=c=black@0.0:s={width}x{height},format=rgba",
        "-vf",
        ",".join(filters),
        "-frames:v",
        "1",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgba",
        "-",
    ]
    res = subprocess.run(cmd, capture_output=True, check=True)
    return np.frombuffer(res.stdout, dtype=np.uint8).reshape(height, width, 4).copy()


def alpha_composite(base_rgb: np.ndarray, overlay_rgba: np.ndarray) -> None:
    """In-place alpha blend of an RGBA overlay onto an RGB uint8 canvas."""
    alpha = overlay_rgba[:, :, 3:4].astype(np.float32) / 255.0
    if not np.any(alpha):
        return
    blended = (
        base_rgb.astype(np.float32) * (1.0 - alpha)
        + overlay_rgba[:, :, :3].astype(np.float32) * alpha
    )
    np.clip(blended + 0.5, 0, 255, out=blended)
    base_rgb[:] = blended.astype(np.uint8)


def _rounded_rect_mask(h: int, w: int, radius: int, scale: int = 2) -> np.ndarray:
    """Create a smooth anti-aliased float32 mask in [0, 1] for a rounded rectangle."""
    sh, sw = h * scale, w * scale
    sr = max(0, min(radius * scale, min(sh, sw) // 2))
    mask = np.zeros((sh, sw), dtype=np.uint8)
    if sr <= 0:
        mask[:, :] = 255
    else:
        cv2.rectangle(mask, (sr, 0), (sw - sr - 1, sh - 1), 255, -1)
        cv2.rectangle(mask, (0, sr), (sw - 1, sh - sr - 1), 255, -1)
        for cx, cy in (
            (sr, sr),
            (sw - sr - 1, sr),
            (sr, sh - sr - 1),
            (sw - sr - 1, sh - sr - 1),
        ):
            cv2.circle(mask, (cx, cy), sr, 255, -1)
    if scale > 1:
        mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_AREA)
    return mask.astype(np.float32) / 255.0


def draw_rounded_box(
    canvas: np.ndarray,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    *,
    fill: tuple[int, int, int] | None = None,
    fill_alpha: float = 1.0,
    border: tuple[int, int, int] | None = None,
    border_width: int = 1,
    radius: int = 10,
) -> None:
    """Draw an anti-aliased rounded box with optional fill and crisp border."""
    w = x1 - x0
    h = y1 - y0
    if w <= 0 or h <= 0:
        return
    roi = canvas[y0:y1, x0:x1].astype(np.float32)
    outer = _rounded_rect_mask(h, w, radius)

    if fill is not None:
        a = (outer * fill_alpha)[:, :, None]
        roi = roi * (1.0 - a) + np.array(fill, dtype=np.float32)[None, None, :] * a

    if border is not None and border_width > 0:
        inner_w = max(0, w - 2 * border_width)
        inner_h = max(0, h - 2 * border_width)
        inner_full = np.zeros((h, w), dtype=np.float32)
        if inner_w > 0 and inner_h > 0:
            inner_full[border_width : h - border_width, border_width : w - border_width] = (
                _rounded_rect_mask(inner_h, inner_w, max(0, radius - border_width))
            )
        ring = np.clip(outer - inner_full, 0.0, 1.0)[:, :, None]
        roi = roi * (1.0 - ring) + np.array(border, dtype=np.float32)[None, None, :] * ring

    canvas[y0:y1, x0:x1] = np.clip(roi + 0.5, 0, 255).astype(np.uint8)


def draw_progress_pills(canvas: np.ndarray, active_index: int, y: int = 17, x_right: int = 702) -> None:
    """Draw 4 subtle progress indicator pills in the top-right header."""
    pill_w, pill_h, gap = 14, 4, 5
    total_w = 4 * pill_w + 3 * gap
    x_start = x_right - total_w
    for idx in range(4):
        px0 = x_start + idx * (pill_w + gap)
        color = MINT if idx == active_index else (55, 76, 98) if idx < active_index else (36, 50, 66)
        draw_rounded_box(canvas, px0, y, px0 + pill_w, y + pill_h, fill=color, radius=2)


def draw_header_bar(canvas: np.ndarray, active_index: int) -> None:
    """Draw the shared dark top chrome strip."""
    canvas[0:38, :] = BG_HEADER
    canvas[38:39, :] = (36, 51, 67)
    cv2.circle(canvas, (22, 19), 4, MINT, -1, cv2.LINE_AA)
    draw_progress_pills(canvas, active_index=active_index, y=17, x_right=702)


def draw_split_divider(
    canvas: np.ndarray,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    split_x: int,
) -> None:
    """Draw a high-contrast cyan/mint wipe divider with circular grab handle."""
    sx = max(x0 + 2, min(x1 - 3, split_x))
    # Subtle dark contrast halo on either side so divider pops on bright or dark pixels
    canvas[y0:y1, sx - 2 : sx - 1] = (11, 16, 22)
    canvas[y0:y1, sx + 1 : sx + 2] = (11, 16, 22)
    # Bright 2px cyan/mint divider core
    canvas[y0:y1, sx - 1 : sx + 1] = CYAN

    # Circular handle knob centered vertically
    cy = (y0 + y1) // 2
    r = 12
    # Translucent dark fill
    hy0, hy1 = cy - r - 2, cy + r + 3
    hx0, hx1 = sx - r - 2, sx + r + 3
    if hy0 >= y0 and hy1 <= y1 and hx0 >= x0 and hx1 <= x1:
        yy, xx = np.ogrid[hy0:hy1, hx0:hx1]
        dist_sq = (xx - sx) ** 2 + (yy - cy) ** 2
        inside = dist_sq <= (r - 1) ** 2
        roi = canvas[hy0:hy1, hx0:hx1].astype(np.float32)
        roi[inside] = roi[inside] * 0.14 + np.array(BG_DARK, dtype=np.float32) * 0.86
        canvas[hy0:hy1, hx0:hx1] = np.clip(roi + 0.5, 0, 255).astype(np.uint8)
        cv2.circle(canvas, (sx, cy), r, MINT, 2, cv2.LINE_AA)
        # Left & right chevrons (< >)
        left_pts = np.array([[sx - 3, cy - 4], [sx - 7, cy], [sx - 3, cy + 4]], dtype=np.int32)
        right_pts = np.array([[sx + 3, cy - 4], [sx + 7, cy], [sx + 3, cy + 4]], dtype=np.int32)
        cv2.polylines(canvas, [left_pts, right_pts], False, TEXT_PRI, 1, cv2.LINE_AA)


def draw_corner_reticle(
    canvas: np.ndarray,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    color: tuple[int, int, int] = CYAN,
    arm: int = 12,
    thickness: int = 2,
) -> None:
    """Draw crisp viewfinder corner brackets around a detail region."""
    corners = (
        ((x0, y0 + arm), (x0, y0), (x0 + arm, y0)),
        ((x1 - arm, y0), (x1, y0), (x1, y0 + arm)),
        ((x0, y1 - arm), (x0, y1), (x0 + arm, y1)),
        ((x1 - arm, y1), (x1, y1), (x1, y1 - arm)),
    )
    for p0, p1, p2 in corners:
        pts = np.array([p0, p1, p2], dtype=np.int32)
        cv2.polylines(canvas, [pts], False, (11, 16, 22), thickness + 2, cv2.LINE_AA)
        cv2.polylines(canvas, [pts], False, color, thickness, cv2.LINE_AA)


def draw_split_meter(
    canvas: np.ndarray,
    x0: int,
    y0: int,
    width: int,
    split_frac: float,
) -> None:
    """Draw a compact horizontal progress bar showing the current Before/After split."""
    h = 7
    draw_rounded_box(canvas, x0, y0, x0 + width, y0 + h, fill=(13, 19, 26), radius=3)
    split_px = int(round(width * max(0.0, min(1.0, split_frac))))
    if split_px > 2:
        draw_rounded_box(canvas, x0, y0, x0 + split_px, y0 + h, fill=AMBER, radius=3)
    if width - split_px > 2:
        draw_rounded_box(canvas, x0 + split_px, y0, x0 + width, y0 + h, fill=MINT, radius=3)
    px = max(x0 + 2, min(x0 + width - 3, x0 + split_px))
    cv2.rectangle(canvas, (px - 1, y0 - 2), (px + 1, y0 + h + 1), TEXT_PRI, -1)


def cosine_ease(t: float) -> float:
    """Smooth cosine ease-in-out mapping [0, 1] -> [0, 1]."""
    t_clamped = max(0.0, min(1.0, t))
    return 0.5 - 0.5 * math.cos(math.pi * t_clamped)


def crop_zoom(
    image: np.ndarray,
    cx: float,
    cy: float,
    out_w: int,
    out_h: int,
    zoom: float,
) -> np.ndarray:
    """Extract a centered region at the specified zoom factor and resize via bicubic."""
    src_h, src_w = image.shape[:2]
    crop_w = max(8, int(round(out_w / zoom)))
    crop_h = max(8, int(round(out_h / zoom)))
    x0 = int(round(cx - crop_w / 2.0))
    y0 = int(round(cy - crop_h / 2.0))
    x0 = max(0, min(src_w - crop_w, x0))
    y0 = max(0, min(src_h - crop_h, y0))
    patch = image[y0 : y0 + crop_h, x0 : x0 + crop_w]
    return cv2.resize(patch, (out_w, out_h), interpolation=cv2.INTER_CUBIC)


def build_segment1_terminal(
    ffmpeg_bin: str,
    fonts: dict[str, str],
    parking: SceneMetrics,
) -> list[np.ndarray]:
    """Segment 1 (11 frames, 2.75s): Dark terminal showing real CLI & measured Apple M6 stats."""
    base = np.full((HEIGHT, WIDTH, 3), BG_DEEP, dtype=np.uint8)
    # Terminal window frame
    draw_rounded_box(
        base, 24, 22, 696, 383, fill=TERM_BG, border=(43, 59, 78), border_width=1, radius=12
    )
    # Title bar fill (top rounded corners + flat bottom)
    draw_rounded_box(base, 25, 23, 695, 55, fill=TERM_BAR, radius=11)
    base[44:55, 25:695] = TERM_BAR
    base[55:56, 25:695] = (38, 53, 70)

    # macOS traffic lights
    cv2.circle(base, (46, 39), 5, (239, 107, 107), -1, cv2.LINE_AA)
    cv2.circle(base, (64, 39), 5, (242, 194, 101), -1, cv2.LINE_AA)
    cv2.circle(base, (82, 39), 5, MINT, -1, cv2.LINE_AA)
    draw_progress_pills(base, active_index=0, y=37, x_right=678)

    # Render static chrome + full command & output text layers once via ffmpeg drawtext
    title_text = f"disparity-deblur  —  {parking.host_chip} ({parking.host_arch} · {parking.host_cores}-core)"
    cmd_line1_prefix = "uv run disparity-deblur --blurred 05_new1"
    cmd_line1 = "uv run disparity-deblur --blurred 05_new1_parking/blurred.png \\"
    cmd_line2 = "--noisy noisy.png --backend native-cpp"

    header_rgba = render_text_layer(
        ffmpeg_bin,
        fonts,
        WIDTH,
        HEIGHT,
        [
            TextSpec(
                title_text,
                x=0,
                y=32,
                size=12,
                color="0x9CB0C5FF",
                font="sans_reg",
                align="center",
                box_x0=24,
                box_w=672,
            ),
            TextSpec("$", x=44, y=73, size=13, color="0x68D6A5FF", font="mono"),
        ],
    )
    cmd1_prefix_rgba = render_text_layer(
        ffmpeg_bin,
        fonts,
        WIDTH,
        HEIGHT,
        [TextSpec(cmd_line1_prefix, x=60, y=73, size=13, color="0xEDF3FAFF", font="mono")],
    )
    cmd1_rgba = render_text_layer(
        ffmpeg_bin,
        fonts,
        WIDTH,
        HEIGHT,
        [TextSpec(cmd_line1, x=60, y=73, size=13, color="0xEDF3FAFF", font="mono")],
    )
    cmd2_rgba = render_text_layer(
        ffmpeg_bin,
        fonts,
        WIDTH,
        HEIGHT,
        [TextSpec(cmd_line2, x=76, y=94, size=13, color="0x8EB9FFFF", font="mono")],
    )

    row_specs = [
        [
            TextSpec("[scene]", x=44, y=136, size=13, color="0x7F93A8FF", font="mono"),
            TextSpec(parking.scene_id, x=134, y=136, size=13, color="0xEDF3FAFF", font="mono"),
            TextSpec(
                f"{parking.width}×{parking.height} · {parking.regions_count} disparity regions · {parking.kernel_size}px PSF",
                x=276,
                y=136,
                size=13,
                color="0x9CB0C5FF",
                font="mono",
            ),
        ],
        [
            TextSpec("[backend]", x=44, y=163, size=13, color="0x7F93A8FF", font="mono"),
            TextSpec("native-cpp", x=134, y=163, size=13, color="0x8EB9FFFF", font="mono"),
            TextSpec(
                "C++17 Bluestein FFT (float64 · GIL-free)",
                x=276,
                y=163,
                size=13,
                color="0x9CB0C5FF",
                font="mono",
            ),
        ],
        [
            TextSpec("[runtime]", x=44, y=190, size=13, color="0x7F93A8FF", font="mono"),
            TextSpec(
                f"{parking.cpp_e2e_s:.2f}s e2e", x=134, y=190, size=13, color="0x68D6A5FF", font="mono"
            ),
            TextSpec(
                f"({parking.cpp_core_s:.2f}s core) · {parking.host_chip} measured median",
                x=276,
                y=190,
                size=13,
                color="0xEDF3FAFF",
                font="mono",
            ),
        ],
        [
            TextSpec("[numpy]", x=44, y=217, size=13, color="0x7F93A8FF", font="mono"),
            TextSpec(
                f"{parking.numpy_e2e_s:.2f}s e2e", x=134, y=217, size=13, color="0x8EB9FFFF", font="mono"
            ),
            TextSpec(
                f"({parking.numpy_core_s:.2f}s core) · pocketfft reference",
                x=276,
                y=217,
                size=13,
                color="0x9CB0C5FF",
                font="mono",
            ),
        ],
        [
            TextSpec("[parity]", x=44, y=244, size=13, color="0x7F93A8FF", font="mono"),
            TextSpec(
                f"{parking.max_uint8_diff} uint8 diff",
                x=134,
                y=244,
                size=13,
                color="0x68D6A5FF",
                font="mono",
            ),
            TextSpec(
                f"max |err| = {parking.max_abs_err:.2e} vs numpy ref",
                x=276,
                y=244,
                size=13,
                color="0x9CB0C5FF",
                font="mono",
            ),
        ],
    ]
    # Render all 5 output rows in one ffmpeg call and slice vertically by row band
    all_rows_rgba = render_text_layer(
        ffmpeg_bin, fonts, WIDTH, HEIGHT, [spec for group in row_specs for spec in group]
    )
    row_y_cuts = (158, 185, 212, 239, 268)

    banner_rgba = render_text_layer(
        ffmpeg_bin,
        fonts,
        WIDTH,
        HEIGHT,
        [
            TextSpec(
                "0 hallucinated pixels · 100% deterministic",
                x=0,
                y=297,
                size=16,
                color="0x68D6A5FF",
                font="sans_bold",
                align="center",
                box_x0=44,
                box_w=632,
            ),
            TextSpec(
                f"Real {parking.host_chip} measurements (benchmarks/apple_silicon_m6.json) · zero generative synthesis",
                x=0,
                y=322,
                size=11,
                color="0xB9D2C8FF",
                font="sans_reg",
                align="center",
                box_x0=44,
                box_w=632,
            ),
            TextSpec(
                "saved -> 05_new1_parking/result.png   (next: horizontal before/after wipe)",
                x=44,
                y=358,
                size=11,
                color="0x6E859CFF",
                font="mono",
            ),
        ],
    )

    alpha_composite(base, header_rgba)
    frames: list[np.ndarray] = []

    for idx in range(11):
        frame = base.copy()
        if idx == 0:
            # Typing first command line cleanly on character boundary
            alpha_composite(frame, cmd1_prefix_rgba)
            # Place cursor right after rendered text
            nz = np.where(cmd1_prefix_rgba[70:90, :, 3] > 20)[1]
            cur_x = int(nz.max()) + 4 if nz.size else 385
            cv2.rectangle(frame, (cur_x, 73), (cur_x + 7, 88), MINT, -1)
        elif idx == 1:
            # Full 2-line command typed, ready to execute
            alpha_composite(frame, cmd1_rgba)
            alpha_composite(frame, cmd2_rgba)
            nz = np.where(cmd2_rgba[90:112, :, 3] > 20)[1]
            cur_x = int(nz.max()) + 4 if nz.size else 378
            cv2.rectangle(frame, (cur_x, 94), (cur_x + 7, 109), MINT, -1)
        else:
            alpha_composite(frame, cmd1_rgba)
            alpha_composite(frame, cmd2_rgba)
            frame[122:123, 44:676] = (34, 48, 65)

            if idx == 2:
                rows_shown = 2
            elif idx == 3:
                rows_shown = 3
            elif idx == 4:
                rows_shown = 4
            else:
                rows_shown = 5

            cut_y = row_y_cuts[rows_shown - 1]
            rows_slice = np.zeros_like(all_rows_rgba)
            rows_slice[:cut_y, :, :] = all_rows_rgba[:cut_y, :, :]
            alpha_composite(frame, rows_slice)

            if idx >= 6:
                draw_rounded_box(
                    frame,
                    44,
                    282,
                    676,
                    346,
                    fill=EMERALD_BG,
                    border=EMERALD_BORDER,
                    border_width=1,
                    radius=10,
                )
                alpha_composite(frame, banner_rgba)

        frames.append(frame)

    return frames


def build_segment2_parking_wipe(
    ffmpeg_bin: str,
    fonts: dict[str, str],
    parking: SceneMetrics,
    blurred_rgb: np.ndarray,
    restored_rgb: np.ndarray,
) -> list[np.ndarray]:
    """Segment 2 (18 frames, 4.50s): Smooth horizontal Before/After wipe over 05_new1_parking."""
    stage_x0, stage_y0, stage_size = 18, 48, 344
    stage_x1, stage_y1 = stage_x0 + stage_size, stage_y0 + stage_size

    blurred_sq = cv2.resize(blurred_rgb, (stage_size, stage_size), interpolation=cv2.INTER_AREA)
    restored_sq = cv2.resize(restored_rgb, (stage_size, stage_size), interpolation=cv2.INTER_AREA)

    # Static background & right telemetry cards
    base = np.full((HEIGHT, WIDTH, 3), BG_DARK, dtype=np.uint8)
    draw_header_bar(base, active_index=1)

    # Photo frame border
    draw_rounded_box(
        base, stage_x0 - 1, stage_y0 - 1, stage_x1 + 1, stage_y1 + 1, border=(53, 81, 101), border_width=1, radius=2
    )
    # Right sidebar cards (x = 378..702, w = 324)
    draw_rounded_box(base, 378, 48, 702, 180, fill=CARD_BG, border=CARD_BORDER, border_width=1, radius=10)
    draw_rounded_box(base, 378, 192, 702, 316, fill=CARD_BG, border=CARD_BORDER, border_width=1, radius=10)
    draw_rounded_box(
        base, 378, 328, 702, 392, fill=EMERALD_BG, border=EMERALD_BORDER, border_width=1, radius=10
    )

    static_rgba = render_text_layer(
        ffmpeg_bin,
        fonts,
        WIDTH,
        HEIGHT,
        [
            # Header
            TextSpec("BEFORE / AFTER WIPE", x=34, y=13, size=12, color="0x68D6A5FF", font="sans_bold"),
            TextSpec(
                f"·  {parking.scene_id} ({parking.width}×{parking.height})",
                x=180,
                y=13,
                size=12,
                color="0xC0CCDAFF",
                font="sans_reg",
            ),
            # Card 1: Scene info
            TextSpec("SPACE-VARIANT RESTORATION", x=394, y=62, size=10, color="0x8EB9FFFF", font="sans_bold"),
            TextSpec('Parking Pillar "33 / B2"', x=394, y=80, size=18, color="0xEDF3FAFF", font="sans_bold"),
            TextSpec(
                f"{parking.regions_count} disparity regions · regional TV/L1 FFT",
                x=394,
                y=106,
                size=12,
                color="0x9CB0C5FF",
                font="sans_reg",
            ),
            TextSpec("BLURRED", x=394, y=155, size=10, color="0xF59E6CFF", font="sans_bold"),
            TextSpec("RESTORED", x=686, y=155, size=10, color="0x68D6A5FF", font="sans_bold", align="right"),
            # Card 2: Apple M6 telemetry
            TextSpec(
                f"{parking.host_chip.upper()} MEASURED ({parking.width}×{parking.height})",
                x=394,
                y=205,
                size=10,
                color="0x68D6A5FF",
                font="sans_bold",
            ),
            TextSpec("native-cpp", x=394, y=227, size=12, color="0x8DA1B5FF", font="mono"),
            TextSpec(
                f"{parking.cpp_e2e_s:.2f}s e2e ({parking.cpp_core_s:.2f}s core)",
                x=686,
                y=227,
                size=12,
                color="0xEDF3FAFF",
                font="mono",
                align="right",
            ),
            TextSpec("numpy ref", x=394, y=248, size=12, color="0x8DA1B5FF", font="mono"),
            TextSpec(
                f"{parking.numpy_e2e_s:.2f}s e2e ({parking.numpy_core_s:.2f}s core)",
                x=686,
                y=248,
                size=12,
                color="0x8EB9FFFF",
                font="mono",
                align="right",
            ),
            TextSpec("parity", x=394, y=269, size=12, color="0x8DA1B5FF", font="mono"),
            TextSpec(
                f"{parking.max_uint8_diff} uint8 diff ({parking.max_abs_err:.2e})",
                x=686,
                y=269,
                size=12,
                color="0x68D6A5FF",
                font="mono",
                align="right",
            ),
            TextSpec("objective", x=394, y=290, size=12, color="0x8DA1B5FF", font="mono"),
            TextSpec(
                f"{parking.objective:.4f} (no-ref proxy)",
                x=686,
                y=290,
                size=12,
                color="0xC0CCDAFF",
                font="mono",
                align="right",
            ),
            # Card 3: Deterministic badge
            TextSpec("0 hallucinated pixels · deterministic", x=394, y=342, size=13, color="0x68D6A5FF", font="sans_bold"),
            TextSpec(
                'Recovers real "33 / B2" signage — no synthesis',
                x=394,
                y=364,
                size=11,
                color="0xB9D2C8FF",
                font="sans_reg",
            ),
        ],
    )
    alpha_composite(base, static_rgba)

    # Pre-render badge text layers once
    blurred_badge_rgba = render_text_layer(
        ffmpeg_bin,
        fonts,
        WIDTH,
        HEIGHT,
        [
            TextSpec(
                "BLURRED",
                x=0,
                y=63,
                size=11,
                color="0xF59E6CFF",
                font="sans_bold",
                align="center",
                box_x0=28,
                box_w=76,
            )
        ],
    )
    restored_badge_rgba = render_text_layer(
        ffmpeg_bin,
        fonts,
        WIDTH,
        HEIGHT,
        [
            TextSpec(
                "RESTORED",
                x=0,
                y=63,
                size=11,
                color="0x68D6A5FF",
                font="sans_bold",
                align="center",
                box_x0=268,
                box_w=84,
            )
        ],
    )
    zoom_hint_rgba = render_text_layer(
        ffmpeg_bin,
        fonts,
        WIDTH,
        HEIGHT,
        [
            TextSpec(
                "2.5× ZOOM",
                x=0,
                y=104,
                size=10,
                color="0x5CE1E6FF",
                font="sans_bold",
                align="center",
                box_x0=138,
                box_w=78,
            )
        ],
    )

    # 18-frame eased wipe trajectory:
    # hold blurred -> sweep cleanly over "33 / B2" pillar (x~0.45) -> hold restored -> settle on pillar
    splits: list[float] = [0.86, 0.86]
    for step in range(1, 11):
        splits.append(0.86 - (0.86 - 0.12) * cosine_ease(step / 10.0))
    splits.extend([0.12, 0.12, 0.12])
    for step in range(1, 4):
        splits.append(0.12 + (0.44 - 0.12) * cosine_ease(step / 3.0))

    # Pillar "33 / B2" region mapped into 344x344 viewport (cx=236/512, cy=164/512)
    scale_f = stage_size / 512.0
    rx0 = stage_x0 + int(round((236 - 65) * scale_f))
    ry0 = stage_y0 + int(round((164 - 52) * scale_f))
    rx1 = stage_x0 + int(round((236 + 65) * scale_f))
    ry1 = stage_y0 + int(round((164 + 52) * scale_f))

    frames: list[np.ndarray] = []
    for idx, split in enumerate(splits):
        frame = base.copy()
        split_offset = int(round(stage_size * split))
        split_x = stage_x0 + split_offset

        # Composite before (left) and after (right)
        composite = restored_sq.copy()
        if split_offset > 0:
            composite[:, :split_offset, :] = blurred_sq[:, :split_offset, :]
        frame[stage_y0:stage_y1, stage_x0:stage_x1] = composite

        # Corner badges inside photo stage
        if split > 0.30:
            draw_rounded_box(
                frame, 28, 57, 104, 80, fill=BG_DARK, fill_alpha=0.84, border=AMBER, border_width=1, radius=6
            )
            alpha_composite(frame, blurred_badge_rgba)
        if split < 0.72:
            draw_rounded_box(
                frame, 268, 57, 352, 80, fill=BG_DARK, fill_alpha=0.84, border=MINT, border_width=1, radius=6
            )
            alpha_composite(frame, restored_badge_rgba)

        # Divider line + circular handle
        draw_split_divider(frame, stage_x0, stage_y0, stage_x1, stage_y1, split_x)

        # Cue the upcoming 2.5x zoom on the final 2 frames (badge cleanly above reticle, zero handle overlap)
        if idx >= 16:
            draw_corner_reticle(frame, rx0, ry0, rx1, ry1, color=CYAN, arm=11, thickness=2)
            draw_rounded_box(
                frame, 138, 100, 216, 118, fill=BG_DARK, fill_alpha=0.88, border=CYAN, border_width=1, radius=5
            )
            alpha_composite(frame, zoom_hint_rgba)

        # Update right-sidebar split bar
        draw_split_meter(frame, 394, 138, 292, split)

        frames.append(frame)

    return frames


def build_segment3_zoom_callout(
    ffmpeg_bin: str,
    fonts: dict[str, str],
    blurred_rgb: np.ndarray,
    restored_rgb: np.ndarray,
) -> list[np.ndarray]:
    """Segment 3 (13 frames, 3.25s): Side-by-side 2.5x zoomed detail callout of '33 / B2'."""
    base = np.full((HEIGHT, WIDTH, 3), BG_DARK, dtype=np.uint8)
    draw_header_bar(base, active_index=2)

    # Left card (Blurred) and Right card (Deterministic Restored)
    draw_rounded_box(base, 18, 48, 352, 352, fill=CARD_BG, border=AMBER_BORDER, border_width=1, radius=10)
    draw_rounded_box(base, 19, 49, 351, 81, fill=AMBER_BG, radius=9)
    base[71:81, 19:351] = AMBER_BG
    base[81:82, 19:351] = AMBER_BORDER
    cv2.circle(base, (33, 65), 4, AMBER, -1, cv2.LINE_AA)

    draw_rounded_box(base, 368, 48, 702, 352, fill=CARD_BG, border=EMERALD_BORDER, border_width=1, radius=10)
    draw_rounded_box(base, 369, 49, 701, 81, fill=EMERALD_BG, radius=9)
    base[71:81, 369:701] = EMERALD_BG
    base[81:82, 369:701] = EMERALD_BORDER
    cv2.circle(base, (383, 65), 4, MINT, -1, cv2.LINE_AA)

    # Subtle disclosure footer bar
    draw_rounded_box(base, 18, 363, 702, 395, fill=(20, 28, 37), border=(36, 51, 67), border_width=1, radius=8)

    static_rgba = render_text_layer(
        ffmpeg_bin,
        fonts,
        WIDTH,
        HEIGHT,
        [
            TextSpec("2.5× DETAIL CALLOUT", x=34, y=13, size=12, color="0x68D6A5FF", font="sans_bold"),
            TextSpec(
                '·  05_new1_parking Pillar "33 / B2" — Zero Generative Fabrication',
                x=180,
                y=13,
                size=12,
                color="0xC0CCDAFF",
                font="sans_reg",
            ),
            TextSpec("BLURRED INPUT", x=45, y=58, size=13, color="0xF59E6CFF", font="sans_bold"),
            TextSpec("2.5× ZOOM", x=340, y=60, size=11, color="0x9CB0C5FF", font="mono", align="right"),
            TextSpec("DETERMINISTIC RESTORED", x=395, y=58, size=13, color="0x68D6A5FF", font="sans_bold"),
            TextSpec("2.5× ZOOM", x=690, y=60, size=11, color="0x68D6A5FF", font="mono", align="right"),
            TextSpec(
                "disclosed 35% regional TV/L1 + 65% guided denoised structure",
                x=0,
                y=373,
                size=12,
                color="0xA4B9CEFF",
                font="sans_reg",
                align="center",
                box_x0=18,
                box_w=684,
            ),
        ],
    )
    alpha_composite(base, static_rgba)

    callout_pill_rgba = render_text_layer(
        ffmpeg_bin,
        fonts,
        WIDTH,
        HEIGHT,
        [
            TextSpec(
                'Sharp "33 / B2" · 0 synthetic texture',
                x=0,
                y=318,
                size=11,
                color="0x68D6A5FF",
                font="sans_bold",
                align="center",
                box_x0=448,
                box_w=240,
            )
        ],
    )

    vp_w, vp_h = 322, 260
    lx0, ly0 = 24, 86
    rx0, ry0 = 374, 86
    pillar_cx, pillar_cy = 236.0, 164.0

    # Brief smooth zoom-in (1.6x -> 2.05x -> 2.5x), then rock-steady 2.5x hold for 10 frames (2.5s)
    zoom_levels = [1.60, 2.05] + [2.50] * 11

    frames: list[np.ndarray] = []
    for idx, zoom in enumerate(zoom_levels):
        frame = base.copy()
        crop_b = crop_zoom(blurred_rgb, pillar_cx, pillar_cy, vp_w, vp_h, zoom)
        crop_r = crop_zoom(restored_rgb, pillar_cx, pillar_cy, vp_w, vp_h, zoom)

        frame[ly0 : ly0 + vp_h, lx0 : lx0 + vp_w] = crop_b
        frame[ry0 : ry0 + vp_h, rx0 : rx0 + vp_w] = crop_r

        # Highlight brackets around the sharp "33 / B2" digits once fully zoomed
        if idx >= 3:
            # Frame the crisp white "33 / B2" lettering symmetrically
            draw_corner_reticle(frame, rx0 + 122, ry0 + 56, rx0 + 206, ry0 + 196, color=MINT, arm=12, thickness=2)
            draw_rounded_box(
                frame, 448, 312, 688, 336, fill=BG_DARK, fill_alpha=0.86, border=MINT, border_width=1, radius=6
            )
            alpha_composite(frame, callout_pill_rgba)

        frames.append(frame)

    return frames


def build_segment4_building_and_cta(
    ffmpeg_bin: str,
    fonts: dict[str, str],
    building: SceneMetrics,
    blurred_rgb: np.ndarray,
    restored_rgb: np.ndarray,
) -> list[np.ndarray]:
    """Segment 4 (11 frames, 2.75s): 02_building_low_light wipe + GitHub Pages closing banner."""
    # Exact 512:396 ratio = 1.2929 -> 436x337 viewport
    stage_x0, stage_y0, stage_w, stage_h = 18, 48, 436, 337
    stage_x1, stage_y1 = stage_x0 + stage_w, stage_y0 + stage_h

    blurred_fit = cv2.resize(blurred_rgb, (stage_w, stage_h), interpolation=cv2.INTER_AREA)
    restored_fit = cv2.resize(restored_rgb, (stage_w, stage_h), interpolation=cv2.INTER_AREA)

    # Sub-part 4A: 6-frame crisp horizontal wipe on 02_building_low_light
    base = np.full((HEIGHT, WIDTH, 3), BG_DARK, dtype=np.uint8)
    draw_header_bar(base, active_index=3)
    draw_rounded_box(
        base, stage_x0 - 1, stage_y0 - 1, stage_x1 + 1, stage_y1 + 1, border=(53, 81, 101), border_width=1, radius=2
    )

    # Compact right sidebar (x = 470..702, w = 232)
    draw_rounded_box(base, 470, 48, 702, 180, fill=CARD_BG, border=CARD_BORDER, border_width=1, radius=10)
    draw_rounded_box(base, 470, 192, 702, 296, fill=CARD_BG, border=CARD_BORDER, border_width=1, radius=10)
    draw_rounded_box(
        base, 470, 308, 702, 385, fill=EMERALD_BG, border=EMERALD_BORDER, border_width=1, radius=10
    )

    wipe_text_rgba = render_text_layer(
        ffmpeg_bin,
        fonts,
        WIDTH,
        HEIGHT,
        [
            TextSpec("LOW-LIGHT SIGNAGE", x=34, y=13, size=12, color="0x68D6A5FF", font="sans_bold"),
            TextSpec(
                f"·  {building.scene_id} ({building.width}×{building.height})",
                x=176,
                y=13,
                size=12,
                color="0xC0CCDAFF",
                font="sans_reg",
            ),
            # Card 1
            TextSpec("MULTI-SCENE BENCHMARK", x=484, y=62, size=10, color="0x8EB9FFFF", font="sans_bold"),
            TextSpec("Low-Light Building", x=484, y=80, size=16, color="0xEDF3FAFF", font="sans_bold"),
            TextSpec("Korean banner & railing", x=484, y=104, size=12, color="0x9CB0C5FF", font="sans_reg"),
            TextSpec("edge recovery at night", x=484, y=120, size=12, color="0x9CB0C5FF", font="sans_reg"),
            TextSpec("BLURRED", x=484, y=156, size=10, color="0xF59E6CFF", font="sans_bold"),
            TextSpec("RESTORED", x=688, y=156, size=10, color="0x68D6A5FF", font="sans_bold", align="right"),
            # Card 2: Real M6 metrics for 02_building_low_light
            TextSpec(
                f"{building.host_chip.upper()} ({building.width}×{building.height})",
                x=484,
                y=205,
                size=10,
                color="0x68D6A5FF",
                font="sans_bold",
            ),
            TextSpec("numpy", x=484, y=227, size=12, color="0x8DA1B5FF", font="mono"),
            TextSpec(f"{building.numpy_e2e_s:.2f}s e2e", x=688, y=227, size=12, color="0x8EB9FFFF", font="mono", align="right"),
            TextSpec("native-cpp", x=484, y=248, size=12, color="0x8DA1B5FF", font="mono"),
            TextSpec(f"{building.cpp_e2e_s:.2f}s e2e", x=688, y=248, size=12, color="0xEDF3FAFF", font="mono", align="right"),
            TextSpec("parity", x=484, y=269, size=12, color="0x8DA1B5FF", font="mono"),
            TextSpec(f"{building.max_uint8_diff} uint8 diff", x=688, y=269, size=12, color="0x68D6A5FF", font="mono", align="right"),
            # Card 3: 5 scenes preview
            TextSpec("5 Public Scenes", x=484, y=321, size=13, color="0x68D6A5FF", font="sans_bold"),
            TextSpec("Parking · Mat3 · Building", x=484, y=342, size=11, color="0xB9D2C8FF", font="sans_reg"),
            TextSpec("DF2 Motion · GoPro Ref", x=484, y=359, size=11, color="0xB9D2C8FF", font="sans_reg"),
        ],
    )
    alpha_composite(base, wipe_text_rgba)

    blurred_badge_rgba = render_text_layer(
        ffmpeg_bin,
        fonts,
        WIDTH,
        HEIGHT,
        [
            TextSpec(
                "BLURRED",
                x=0,
                y=63,
                size=11,
                color="0xF59E6CFF",
                font="sans_bold",
                align="center",
                box_x0=28,
                box_w=76,
            )
        ],
    )
    restored_badge_rgba = render_text_layer(
        ffmpeg_bin,
        fonts,
        WIDTH,
        HEIGHT,
        [
            TextSpec(
                "RESTORED",
                x=0,
                y=63,
                size=11,
                color="0x68D6A5FF",
                font="sans_bold",
                align="center",
                box_x0=360,
                box_w=84,
            )
        ],
    )

    frames: list[np.ndarray] = []
    wipe_splits = [0.85, 0.70, 0.54, 0.38, 0.22, 0.12]
    for split in wipe_splits:
        frame = base.copy()
        split_offset = int(round(stage_w * split))
        split_x = stage_x0 + split_offset

        composite = restored_fit.copy()
        if split_offset > 0:
            composite[:, :split_offset, :] = blurred_fit[:, :split_offset, :]
        frame[stage_y0:stage_y1, stage_x0:stage_x1] = composite

        if split > 0.26:
            draw_rounded_box(
                frame, 28, 57, 104, 80, fill=BG_DARK, fill_alpha=0.84, border=AMBER, border_width=1, radius=6
            )
            alpha_composite(frame, blurred_badge_rgba)
        if split < 0.74:
            draw_rounded_box(
                frame, 360, 57, 444, 80, fill=BG_DARK, fill_alpha=0.84, border=MINT, border_width=1, radius=6
            )
            alpha_composite(frame, restored_badge_rgba)

        draw_split_divider(frame, stage_x0, stage_y0, stage_x1, stage_y1, split_x)
        draw_split_meter(frame, 484, 140, 204, split)
        frames.append(frame)

    # Sub-part 4B: Closing banner (5 frames = 1.25s crisp readable hold)
    closing = np.full((HEIGHT, WIDTH, 3), BG_DEEP, dtype=np.uint8)
    # Subtle dimmed restored scene texture in background for rich depth
    bg_thumb = cv2.resize(restored_rgb, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)
    closing = np.clip(bg_thumb.astype(np.float32) * 0.16 + np.array(BG_DEEP, dtype=np.float32) * 0.84, 0, 255).astype(
        np.uint8
    )
    draw_header_bar(closing, active_index=3)

    # Centered hero CTA card (x = 36..684, w = 648, y = 72..354, h = 282)
    draw_rounded_box(
        closing, 36, 72, 684, 354, fill=(18, 25, 35), fill_alpha=0.96, border=CARD_BORDER_HI, border_width=1, radius=14
    )
    # Accent mint bar at top of card
    draw_rounded_box(closing, 240, 72, 480, 76, fill=MINT, radius=2)

    # 5 scene pills neatly aligned in a single row
    pill_labels = ("Parking 33/B2", "Living Room Mat3", "Low-Light Building", "DF2 Motion", "GoPro Flower")
    pill_widths = (106, 122, 126, 94, 102)
    pill_gap = 10
    total_pills_w = sum(pill_widths) + pill_gap * (len(pill_widths) - 1)
    px = (WIDTH - total_pills_w) // 2
    pill_specs: list[TextSpec] = []
    for label, pw in zip(pill_labels, pill_widths):
        draw_rounded_box(closing, px, 224, px + pw, 252, fill=(25, 36, 50), border=(46, 68, 90), border_width=1, radius=7)
        pill_specs.append(
            TextSpec(label, x=0, y=232, size=11, color="0xC0CCDAFF", font="sans_reg", align="center", box_x0=px, box_w=pw)
        )
        px += pw + pill_gap

    # Bottom command / deterministic pill inside CTA card (generous width for zero text clipping)
    draw_rounded_box(
        closing, 64, 276, 656, 326, fill=EMERALD_BG, border=EMERALD_BORDER, border_width=1, radius=10
    )

    cta_text_rgba = render_text_layer(
        ffmpeg_bin,
        fonts,
        WIDTH,
        HEIGHT,
        [
            TextSpec("INTERACTIVE GALLERY", x=34, y=13, size=12, color="0x68D6A5FF", font="sans_bold"),
            TextSpec(
                "·  Disparity-Based Space-Variant Image Deblurring",
                x=184,
                y=13,
                size=12,
                color="0xC0CCDAFF",
                font="sans_reg",
            ),
            TextSpec(
                "2013 PAPER ARCHIVE  ·  2026 DETERMINISTIC RECONSTRUCTION",
                x=0,
                y=102,
                size=11,
                color="0x8EB9FFFF",
                font="sans_bold",
                align="center",
                box_x0=36,
                box_w=648,
            ),
            TextSpec(
                "Interactive 5-Scene Slider & Loupe -> GitHub Pages",
                x=0,
                y=136,
                size=21,
                color="0xEDF3FAFF",
                font="sans_bold",
                align="center",
                box_x0=36,
                box_w=648,
            ),
            TextSpec(
                "2×–4× Dual Magnifying Loupe · 0-Hallucination Callouts · Physics-Based FFT",
                x=0,
                y=176,
                size=13,
                color="0x68D6A5FF",
                font="sans_reg",
                align="center",
                box_x0=36,
                box_w=648,
            ),
            *pill_specs,
            TextSpec(
                "uv run disparity-deblur · 0 hallucinated pixels · 100% deterministic",
                x=0,
                y=294,
                size=12,
                color="0xEDF3FAFF",
                font="mono",
                align="center",
                box_x0=64,
                box_w=592,
            ),
        ],
    )
    alpha_composite(closing, cta_text_rgba)

    for _ in range(5):
        frames.append(closing.copy())

    return frames


def encode_gif(
    *,
    ffmpeg_bin: str,
    frames: list[np.ndarray],
    output_path: Path,
    fps: float = FPS,
    max_colors: int = 160,
    dither: str = "bayer",
    bayer_scale: int = 3,
) -> None:
    """Encode RGB24 frames to a two-pass palette-optimized GIF via ffmpeg stdin pipe."""
    if not frames:
        raise ValueError("Cannot encode empty frame list")
    h, w, c = frames[0].shape
    if c != 3:
        raise ValueError(f"Expected RGB24 frames, got shape {frames[0].shape}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    raw_stream = b"".join(np.ascontiguousarray(frame, dtype=np.uint8).tobytes() for frame in frames)

    if dither == "bayer":
        paletteuse = f"paletteuse=dither=bayer:bayer_scale={bayer_scale}:diff_mode=rectangle"
    else:
        paletteuse = f"paletteuse=dither={dither}:diff_mode=rectangle"

    filter_complex = (
        f"split[s0][s1];"
        f"[s0]palettegen=max_colors={max_colors}:reserve_transparent=0:stats_mode=diff[p];"
        f"[s1][p]{paletteuse}"
    )
    cmd = [
        ffmpeg_bin,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{w}x{h}",
        "-r",
        f"{fps:.6f}",
        "-i",
        "pipe:0",
        "-filter_complex",
        filter_complex,
        "-loop",
        "0",
        str(output_path),
    ]
    subprocess.run(cmd, input=raw_stream, check=True)


def inspect_gif_stdlib(path: Path) -> GifStats:
    """Parse GIF87a/GIF89a header, frame count, and exact duration using Python stdlib only."""
    data = path.read_bytes()
    if len(data) < 13 or data[:6] not in (b"GIF87a", b"GIF89a"):
        raise ValueError(f"Not a valid GIF file: {path}")

    width, height, packed = struct.unpack_from("<HHB", data, 6)
    pos = 13
    if packed & 0x80:
        gct_size = 3 * (1 << ((packed & 0x07) + 1))
        pos += gct_size

    frame_count = 0
    total_cs = 0
    pending_delay_cs = 0

    def skip_sub_blocks(offset: int) -> int:
        while offset < len(data):
            block_len = data[offset]
            offset += 1
            if block_len == 0:
                break
            offset += block_len
        return offset

    while pos < len(data):
        introducer = data[pos]
        pos += 1
        if introducer == 0x3B:  # Trailer
            break
        if introducer == 0x21:  # Extension
            label = data[pos]
            pos += 1
            if label == 0xF9:  # Graphic Control Extension
                block_size = data[pos]
                if block_size >= 4:
                    pending_delay_cs = struct.unpack_from("<H", data, pos + 2)[0]
                pos += 1 + block_size
                if pos < len(data) and data[pos] == 0:
                    pos += 1
            else:
                pos = skip_sub_blocks(pos)
        elif introducer == 0x2C:  # Image Descriptor
            if pos + 9 > len(data):
                break
            img_packed = data[pos + 8]
            pos += 9
            if img_packed & 0x80:
                lct_size = 3 * (1 << ((img_packed & 0x07) + 1))
                pos += lct_size
            pos += 1  # LZW minimum code size
            pos = skip_sub_blocks(pos)
            frame_count += 1
            total_cs += pending_delay_cs
            pending_delay_cs = 0
        else:
            raise ValueError(f"Unexpected GIF block byte 0x{introducer:02x} at offset {pos - 1}")

    return GifStats(
        width=width,
        height=height,
        frame_count=frame_count,
        duration_seconds=total_cs / 100.0,
        file_bytes=len(data),
    )


def generate_readme_gif(
    *,
    repo_root: Path,
    output_path: Path,
    ffmpeg_path: str | None = None,
    max_colors: int = 192,
    dither: str = "bayer",
) -> GifStats:
    """Build all 4 visual showcase segments and write the verified README GIF."""
    ffmpeg_bin = resolve_ffmpeg(ffmpeg_path)
    fonts = resolve_fonts()

    benchmark_path = repo_root / "benchmarks" / "apple_silicon_m6.json"
    parking_metrics = load_benchmark_metrics(benchmark_path, "05_new1_parking")
    building_metrics = load_benchmark_metrics(benchmark_path, "02_building_low_light")

    parking_blurred = load_rgb_image(repo_root / "showcase" / "benchmark" / "05_new1_parking" / "blurred.png")
    parking_restored = load_rgb_image(repo_root / "showcase" / "benchmark" / "05_new1_parking" / "result.png")
    building_blurred = load_rgb_image(repo_root / "showcase" / "benchmark" / "02_building_low_light" / "blurred.png")
    building_restored = load_rgb_image(repo_root / "showcase" / "benchmark" / "02_building_low_light" / "result.png")

    frames: list[np.ndarray] = []
    frames.extend(build_segment1_terminal(ffmpeg_bin, fonts, parking_metrics))
    frames.extend(build_segment2_parking_wipe(ffmpeg_bin, fonts, parking_metrics, parking_blurred, parking_restored))
    frames.extend(build_segment3_zoom_callout(ffmpeg_bin, fonts, parking_blurred, parking_restored))
    frames.extend(
        build_segment4_building_and_cta(ffmpeg_bin, fonts, building_metrics, building_blurred, building_restored)
    )

    encode_gif(
        ffmpeg_bin=ffmpeg_bin,
        frames=frames,
        output_path=output_path,
        fps=FPS,
        max_colors=max_colors,
        dither=dither,
    )

    stats = inspect_gif_stdlib(output_path)
    if stats.width > MAX_WIDTH:
        raise ValueError(f"GIF width {stats.width} exceeds guardrail {MAX_WIDTH}")
    if stats.frame_count > MAX_FRAMES:
        raise ValueError(f"GIF frame count {stats.frame_count} exceeds guardrail {MAX_FRAMES}")
    if stats.file_bytes > MAX_BYTES:
        raise ValueError(f"GIF file size {stats.file_bytes} exceeds guardrail {MAX_BYTES}")
    return stats


def main() -> None:
    """CLI entrypoint for generating docs/assets/demo-cli-restore.gif."""
    default_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=default_root)
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output GIF path (default: <repo-root>/docs/assets/demo-cli-restore.gif)",
    )
    parser.add_argument("--ffmpeg", type=str, default=None)
    parser.add_argument("--max-colors", type=int, default=192)
    parser.add_argument("--dither", choices=("bayer", "sierra2_4a", "floyd_steinberg", "none"), default="bayer")
    args = parser.parse_args()

    repo_root = args.repo_root.resolve()
    output_path = (args.output or (repo_root / "docs" / "assets" / "demo-cli-restore.gif")).resolve()

    stats = generate_readme_gif(
        repo_root=repo_root,
        output_path=output_path,
        ffmpeg_path=args.ffmpeg,
        max_colors=args.max_colors,
        dither=args.dither,
    )
    rel = output_path.relative_to(repo_root).as_posix() if output_path.is_relative_to(repo_root) else str(output_path)
    print(
        f"wrote {rel}: {stats.width}x{stats.height}, {stats.frame_count} frames, "
        f"{stats.duration_seconds:.2f}s, {stats.file_bytes:,} bytes ({stats.file_bytes / (1024 * 1024):.2f} MB)"
    )


if __name__ == "__main__":
    main()
