"""Numbers for the test report.

Two kinds of number, kept apart on purpose:

* segmentation metrics (Dice, IoU, area error) compare a predicted mask with a
  reference mask, so they only mean "accuracy" where a ground truth exists;
* the coverage index scores the placement itself, weighting wound left exposed
  three times as heavily as skin covered needlessly.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

EXPOSED_WEIGHT = 3.0


@dataclass(frozen=True)
class SegmentationMetrics:
    dice: float
    iou: float
    area_error: float


@dataclass(frozen=True)
class PlacementMetrics:
    wound_px: int
    exposed_px: int
    over_px: int
    covered_px: int
    exposed_fraction: float
    over_fraction: float
    coverage_index: float


def _as_bool(mask: np.ndarray) -> np.ndarray:
    return np.asarray(mask).astype(bool)


def dice(predicted: np.ndarray, reference: np.ndarray) -> float:
    """2|A and B| / (|A| + |B|); 1.0 when both are empty."""
    a, b = _as_bool(predicted), _as_bool(reference)
    total = a.sum() + b.sum()
    if total == 0:
        return 1.0
    return float(2.0 * np.logical_and(a, b).sum() / total)


def iou(predicted: np.ndarray, reference: np.ndarray) -> float:
    """|A and B| / |A or B|; 1.0 when both are empty."""
    a, b = _as_bool(predicted), _as_bool(reference)
    union = np.logical_or(a, b).sum()
    if union == 0:
        return 1.0
    return float(np.logical_and(a, b).sum() / union)


def area_error(predicted: np.ndarray, reference: np.ndarray) -> float:
    """Absolute area difference as a fraction of the reference area."""
    reference_area = _as_bool(reference).sum()
    if reference_area == 0:
        return 0.0 if _as_bool(predicted).sum() == 0 else 1.0
    return float(abs(_as_bool(predicted).sum() - reference_area) / reference_area)


def segmentation_metrics(predicted: np.ndarray, reference: np.ndarray) -> SegmentationMetrics:
    return SegmentationMetrics(
        dice=dice(predicted, reference),
        iou=iou(predicted, reference),
        area_error=area_error(predicted, reference),
    )


def coverage_index(
    exposed_px: int,
    over_px: int,
    wound_px: int,
    exposed_weight: float = EXPOSED_WEIGHT,
) -> float:
    """Penalty for a placement: exposed wound counts ``exposed_weight`` times over-coverage.

    Zero is a perfect dressing. Above roughly 1.0 the band-aid is either missing
    the wound or draped over far more skin than the wound needs.
    """
    if wound_px <= 0:
        raise ValueError("wound_px must be positive")
    return float((exposed_weight * exposed_px + over_px) / wound_px)


def placement_metrics(
    wound_mask: np.ndarray,
    bandage_mask: np.ndarray,
    exposed_weight: float = EXPOSED_WEIGHT,
) -> PlacementMetrics:
    wound = _as_bool(wound_mask)
    bandage = _as_bool(bandage_mask)
    wound_px = int(wound.sum())
    if wound_px == 0:
        raise ValueError("wound_mask is empty")
    covered = int(np.logical_and(wound, bandage).sum())
    exposed = wound_px - covered
    over = int(np.logical_and(~wound, bandage).sum())
    return PlacementMetrics(
        wound_px=wound_px,
        exposed_px=exposed,
        over_px=over,
        covered_px=covered,
        exposed_fraction=exposed / wound_px,
        over_fraction=over / wound_px,
        coverage_index=coverage_index(exposed, over, wound_px, exposed_weight),
    )


@dataclass(frozen=True)
class RealismMetrics:
    """How the composite reads at its own edge, rather than how well it segments."""

    seam_delta_e00: float
    boundary_gradient_ratio: float
    noise_sigma_ratio: float


def ciede2000(lab1: np.ndarray, lab2: np.ndarray) -> float:
    """CIEDE2000 colour difference between two Lab triples (scalar form)."""
    l1, a1, b1 = (float(v) for v in lab1)
    l2, a2, b2 = (float(v) for v in lab2)
    c1, c2 = math.hypot(a1, b1), math.hypot(a2, b2)
    c_mean = (c1 + c2) / 2.0
    g = 0.5 * (1.0 - math.sqrt(c_mean**7 / (c_mean**7 + 25.0**7)))
    a1p, a2p = (1.0 + g) * a1, (1.0 + g) * a2
    c1p, c2p = math.hypot(a1p, b1), math.hypot(a2p, b2)
    h1p = math.degrees(math.atan2(b1, a1p)) % 360.0
    h2p = math.degrees(math.atan2(b2, a2p)) % 360.0
    dlp = l2 - l1
    dcp = c2p - c1p
    if c1p * c2p == 0:
        dhp = 0.0
    elif abs(h2p - h1p) <= 180.0:
        dhp = h2p - h1p
    elif h2p - h1p > 180.0:
        dhp = h2p - h1p - 360.0
    else:
        dhp = h2p - h1p + 360.0
    dhp_big = 2.0 * math.sqrt(c1p * c2p) * math.sin(math.radians(dhp) / 2.0)
    lp_mean = (l1 + l2) / 2.0
    cp_mean = (c1p + c2p) / 2.0
    if c1p * c2p == 0:
        hp_mean = h1p + h2p
    elif abs(h1p - h2p) <= 180.0:
        hp_mean = (h1p + h2p) / 2.0
    elif h1p + h2p < 360.0:
        hp_mean = (h1p + h2p + 360.0) / 2.0
    else:
        hp_mean = (h1p + h2p - 360.0) / 2.0
    t = (
        1.0
        - 0.17 * math.cos(math.radians(hp_mean - 30.0))
        + 0.24 * math.cos(math.radians(2.0 * hp_mean))
        + 0.32 * math.cos(math.radians(3.0 * hp_mean + 6.0))
        - 0.20 * math.cos(math.radians(4.0 * hp_mean - 63.0))
    )
    d_theta = 30.0 * math.exp(-(((hp_mean - 275.0) / 25.0) ** 2))
    rc = 2.0 * math.sqrt(cp_mean**7 / (cp_mean**7 + 25.0**7))
    sl = 1.0 + (0.015 * (lp_mean - 50.0) ** 2) / math.sqrt(20.0 + (lp_mean - 50.0) ** 2)
    sc = 1.0 + 0.045 * cp_mean
    sh = 1.0 + 0.015 * cp_mean * t
    rt = -math.sin(math.radians(2.0 * d_theta)) * rc
    return math.sqrt(
        (dlp / sl) ** 2
        + (dcp / sc) ** 2
        + (dhp_big / sh) ** 2
        + rt * (dcp / sc) * (dhp_big / sh)
    )


def _sigma(values: np.ndarray) -> float:
    if values.size < 16:
        return 0.0
    return float(values.std())


def realism_metrics(
    image: np.ndarray,
    footprint: np.ndarray,
    ring: np.ndarray,
    rim_px: int = 3,
) -> RealismMetrics:
    """Edge, texture and grain measurements on the finished composite.

    ``seam_delta_e00`` is the colour step across the boundary, ``boundary_gradient_ratio``
    compares the edge's gradient with the patch's interior (1.0 means no visible step),
    and ``noise_sigma_ratio`` compares the patch's grain with the arm's.
    """
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB).astype(np.float32)
    patch = footprint > 0
    ring_mask = ring > 0
    kernel = np.ones((2 * rim_px + 1,) * 2, np.uint8)
    inner = cv2.erode(patch.astype(np.uint8), kernel) > 0
    rim = patch & ~inner

    if rim.sum() < 8 or ring_mask.sum() < 8:
        seam = 0.0
    else:
        seam = ciede2000(lab[rim].mean(axis=0), lab[ring_mask].mean(axis=0))

    lightness = lab[..., 0]
    gx = cv2.Sobel(lightness, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(lightness, cv2.CV_32F, 0, 1, ksize=3)
    magnitude = np.hypot(gx, gy)
    small = np.ones((5, 5), np.uint8)
    boundary = (cv2.dilate(patch.astype(np.uint8), small) > 0) & ~(
        cv2.erode(patch.astype(np.uint8), small) > 0
    )
    if boundary.sum() < 8 or inner.sum() < 8:
        gradient_ratio = 0.0
    else:
        inside = float(magnitude[inner].mean())
        gradient_ratio = float(magnitude[boundary].mean() / inside) if inside > 1e-6 else 0.0

    residual = lightness - cv2.GaussianBlur(lightness, (0, 0), 1.5)
    # Grain is measured on the smooth part of the patch only. The pad carries real
    # fibre texture now, and a plain residual over the whole footprint would score
    # the weave as grain, which is not what this number is for.
    smooth = inner & (magnitude <= float(np.median(magnitude[inner]))) if inner.any() else inner
    patch_sigma = _sigma(residual[smooth]) if smooth.sum() >= 16 else 0.0
    ring_sigma = _sigma(residual[ring_mask])
    noise_ratio = patch_sigma / ring_sigma if ring_sigma > 1e-6 else 0.0

    return RealismMetrics(
        seam_delta_e00=float(seam),
        boundary_gradient_ratio=float(gradient_ratio),
        noise_sigma_ratio=float(noise_ratio),
    )
