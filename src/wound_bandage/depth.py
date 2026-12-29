"""Monocular depth estimation via Depth Anything V2 Small (quantized ONNX).

Uses the same pinned ``ModelSpec`` / ``ensure_weights`` / ``session_for`` path
as the wound segmenter so weights stay out of git, are verified against a
pinned SHA-256 and byte size, and run on CPU through ``onnxruntime`` with zero
extra dependencies.

Depth is relative (higher = closer to the camera). It drives three things that
a flat 2D perspective quad cannot do:

* **Surface normals & relighting** (Lambertian shading following the actual
  3D curvature of an arm, finger, elbow, or palm crease);
* **Depth-guided mesh warping** (gentle fabric foreshortening across curving
  slopes via ``cv2.remap``);
* **Clean foreground-edge clipping** (fading the bandage where the limb drops
  sharply off into the background instead of relying on a brittle colour mask).
"""

from __future__ import annotations

import math

import cv2
import numpy as np

from .config import OnnxConfig
from .detect_onnx import ModelSpec, ensure_weights, session_for

MODEL_DEPTH = ModelSpec(
    name="Depth Anything V2 Small (quantized ONNX, Apache-2.0)",
    filename="depth_anything_v2_small_q.onnx",
    url=(
        "https://huggingface.co/onnx-community/depth-anything-v2-small/"
        "resolve/main/onnx/model_quantized.onnx"
    ),
    sha256="fcf51f1b230362b28690bb9d1809bf0431f29cad20534e3f589bd7285547f20d",
    size_bytes=27258801,
    input_size=518,
    licence="Apache-2.0",
    source="https://huggingface.co/onnx-community/depth-anything-v2-small",
    provenance="Depth Anything V2 Small (ViT-S DINOv2 encoder, DPT decoder)",
)

_MEAN = np.array([0.485, 0.456, 0.406], np.float32).reshape(3, 1, 1)
_STD = np.array([0.229, 0.224, 0.225], np.float32).reshape(3, 1, 1)


def _resize_to_multiple_of_14(image: np.ndarray, max_side: int) -> np.ndarray:
    """Resize keeping aspect ratio so both sides are multiples of 14."""
    h, w = image.shape[:2]
    scale = float(max_side) / float(max(h, w))
    new_h = max(14, int(round((h * scale) / 14.0)) * 14)
    new_w = max(14, int(round((w * scale) / 14.0)) * 14)
    return cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)


def estimate_depth(image: np.ndarray, config: OnnxConfig | None = None) -> np.ndarray:
    """Return a relative depth map in ``[0, 1]`` (higher = closer to camera)."""
    cfg = config or OnnxConfig()
    session = session_for(cfg, MODEL_DEPTH)
    resized = _resize_to_multiple_of_14(image, int(MODEL_DEPTH.input_size))
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    blob = ((rgb.transpose(2, 0, 1) - _MEAN) / _STD)[None].astype(np.float32)
    input_name = session.get_inputs()[0].name
    raw = session.run(None, {input_name: blob})[0][0].astype(np.float32)
    depth = cv2.resize(raw, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_CUBIC)
    d_min = float(depth.min())
    d_max = float(depth.max())
    if d_max - d_min < 1e-6:
        return np.zeros(image.shape[:2], np.float32)
    return np.clip((depth - d_min) / (d_max - d_min), 0.0, 1.0).astype(np.float32)


def depth_to_normals(
    depth: np.ndarray, smooth_sigma: float = 4.0, strength: float = 18.0
) -> np.ndarray:
    """Estimate smooth unit surface normals ``(H, W, 3)`` from a ``[0, 1]`` depth map."""
    smooth = cv2.GaussianBlur(depth.astype(np.float32), (0, 0), max(0.5, smooth_sigma))
    dx = cv2.Sobel(smooth, cv2.CV_32F, 1, 0, ksize=3) / 8.0
    dy = cv2.Sobel(smooth, cv2.CV_32F, 0, 1, ksize=3) / 8.0
    nx = -dx * float(strength)
    ny = -dy * float(strength)
    nz = np.ones_like(smooth)
    norm = np.sqrt(nx * nx + ny * ny + nz * nz)
    return np.stack([nx / norm, ny / norm, nz / norm], axis=-1).astype(np.float32)


def depth_foreground_mask(
    depth: np.ndarray, wound_mask: np.ndarray | None = None, margin: float = 0.22
) -> np.ndarray:
    """Soft ``[0, 1]`` foreground mask around the wound's depth plane.

    Suppresses pixels where the scene drops abruptly behind the limb (e.g., a
    finger in front of a cloth background) without relying on skin colour.
    """
    if wound_mask is None or not (wound_mask > 0).any():
        return np.ones(depth.shape, np.float32)
    w_vals = depth[wound_mask > 0]
    w_med = float(np.median(w_vals))
    w_iqr = float(np.percentile(w_vals, 75) - np.percentile(w_vals, 25))
    tol = max(float(margin), 3.0 * w_iqr)
    # Keep anything at the wound's depth or closer; softly fade far background drops.
    diff = (w_med - depth)  # positive = behind wound
    soft = np.clip(1.0 - (diff - tol) / max(0.06, 0.35 * tol), 0.0, 1.0)
    # Smooth slightly so the silhouette edge anti-aliases cleanly.
    return cv2.GaussianBlur(soft.astype(np.float32), (0, 0), 1.0)


def depth_shading(
    depth: np.ndarray,
    light: tuple[float, float, float] | None = None,
    smooth_sigma: float = 5.0,
    normal_strength: float = 20.0,
    ambient: float = 0.72,
) -> np.ndarray:
    """Return a gentle Lambertian shading multiplier driven by scene depth normals."""
    normals = depth_to_normals(depth, smooth_sigma=smooth_sigma, strength=normal_strength)
    if light is not None:
        lx, ly, lz = float(light[0]), float(light[1]), float(light[2])
    else:
        lx, ly, lz = 0.45, -0.45, 0.77
    lnorm = math.sqrt(lx * lx + ly * ly + lz * lz)
    if lnorm < 1e-6:
        lx, ly, lz = 0.0, 0.0, 1.0
    else:
        lx, ly, lz = lx / lnorm, ly / lnorm, lz / lnorm
    ndotl = np.clip(
        normals[..., 0] * lx + normals[..., 1] * ly + normals[..., 2] * lz,
        0.0,
        1.0,
    )
    # Keep shading soft so the bandage follows 3D curvature without turning black.
    return np.clip(ambient + (1.0 - ambient) * (ndotl / max(0.35, float(np.median(ndotl)))), 0.65, 1.18).astype(np.float32)


def detect_narrow_limb_wrap(
    depth: np.ndarray,
    wound_mask: np.ndarray,
    wound_center: tuple[float, float],
    wound_length: float,
    wound_width: float,
    tolerance: float = 0.14,
) -> tuple[float, float, float] | None:
    """Detect a narrow cylindrical limb (e.g. a finger) from relative depth.

    When the wound sits on a narrow tube whose foreground occupies under 22% of
    the frame and whose long span exceeds 2.2x its minimum cross-section, a
    real person wraps the band-aid *perpendicularly around* the limb rather
    than laying it along it.

    Returns ``(wrap_angle_deg, cross_span_px, long_span_px)`` or ``None``.
    """
    if wound_mask is None or not (wound_mask > 0).any():
        return None
    w_med = float(np.median(depth[wound_mask > 0]))
    limb3d = (np.abs(depth - w_med) < float(tolerance)).astype(np.uint8)
    fg_frac = float(limb3d.mean())
    if fg_frac >= 0.22:
        return None

    h, w = depth.shape[:2]
    cx, cy = float(wound_center[0]), float(wound_center[1])
    max_d = max(h, w)

    def _span(angle_deg: float) -> float:
        rad = math.radians(angle_deg)
        vx, vy = math.cos(rad), math.sin(rad)
        total = 0.0
        for sign in (-1.0, 1.0):
            last = 0
            for d in range(1, max_d):
                px = int(round(cx + sign * vx * d))
                py = int(round(cy + sign * vy * d))
                if not (0 <= px < w and 0 <= py < h):
                    break
                if limb3d[py, px] > 0 or wound_mask[py, px] > 0:
                    last = d
                else:
                    break
            total += float(last)
        return total

    best_angle = 0.0
    best_span = float("inf")
    for angle in range(0, 180, 5):
        sp = _span(float(angle))
        if sp < best_span:
            best_span = sp
            best_angle = float(angle)

    long_span = _span((best_angle + 90.0) % 180.0)
    if best_span < 12.0 or long_span < 2.2 * best_span:
        return None
    if best_span > 1.6 * max(wound_length, wound_width):
        return None
    return (best_angle, best_span, long_span)


__all__ = [
    "MODEL_DEPTH",
    "depth_foreground_mask",
    "depth_shading",
    "depth_to_normals",
    "detect_narrow_limb_wrap",
    "ensure_weights",
    "estimate_depth",
]
