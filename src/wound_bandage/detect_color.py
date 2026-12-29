"""Classical wound detection: skin-relative redness and darkness, no weights.

The assumption is that a wound is redder and usually darker than the skin around
it, and that the skin is the dominant region of the photo. Both hold for the
photographs in ``samples/`` and neither needs a model download, which is why this
is the default path.

Wounds the same redness as the skin (a clean incision under warm light), or
photos where the arm is a small part of the frame, will not be found. The model
path exists for those, and the gates in :mod:`wound_bandage.gates` are what keep
a false positive from turning into a band-aid on the wrong thing.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .config import DetectionConfig, GateConfig
from .errors import NoSkinFoundError, NoWoundFoundError
from .gates import evaluate_candidate
from .mask import fill_holes, largest_component


@dataclass(frozen=True)
class Detection:
    """A detected wound: a box, a rough mask, the score map and the arm's width."""

    box: tuple[int, int, int, int]
    coarse_mask: np.ndarray
    score: np.ndarray
    source: str
    arm_width_px: float
    limb_mask: np.ndarray


def skin_mask(image: np.ndarray, config: DetectionConfig) -> np.ndarray:
    """Broad YCrCb skin band, closed and reduced to its largest blob."""
    ycrcb = cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb)
    chroma_red = ycrcb[..., 1].astype(np.int16)
    chroma_blue = ycrcb[..., 2].astype(np.int16)
    mask = (
        (chroma_red >= config.skin_cr[0])
        & (chroma_red <= config.skin_cr[1])
        & (chroma_blue >= config.skin_cb[0])
        & (chroma_blue <= config.skin_cb[1])
    ).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    # Keep every sizeable skin blob, not just the biggest: a wound can cut the arm
    # into two pieces in the chroma mask, and dropping one piece would put the
    # wound outside the search region.
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if count <= 1:
        return np.zeros(mask.shape, np.uint8)
    areas = stats[1:, cv2.CC_STAT_AREA]
    largest = float(areas.max())
    keep = [
        label + 1
        for label, area in enumerate(areas)
        if area >= max(64.0, 0.15 * largest)
    ]
    union = np.isin(labels, keep).astype(np.uint8)
    return fill_holes(union) * 255


def arm_region(skin: np.ndarray) -> np.ndarray:
    """The arm including any non-skin pixels inside it.

    A wound is not skin-coloured, so it appears as a hole in the skin mask. Closing
    and filling recovers the limb as one region, which is the area worth searching.
    """
    closed = cv2.morphologyEx(skin, cv2.MORPH_CLOSE, np.ones((21, 21), np.uint8))
    return fill_holes(closed) * 255


def arm_width_px(skin: np.ndarray) -> float:
    """Width of the limb in pixels, from the thickest point of the skin region.

    Twice the largest distance to the region's boundary is the diameter of the
    biggest circle that fits inside the limb, which is a better width estimate
    than a bounding rectangle when the arm runs diagonally across the frame.
    """
    binary = (skin > 0).astype(np.uint8)
    if binary.sum() == 0:
        return 0.0
    distance = cv2.distanceTransform(binary, cv2.DIST_L2, 5)
    return float(2.0 * distance.max())


def robust_threshold(values: np.ndarray, sigma: float, floor: float) -> float:
    """Median plus ``sigma`` robust standard deviations, never below ``floor``.

    A wound is a small part of the frame, so the median sits on healthy skin and
    a mean-based threshold would be dragged up by the wound itself.
    """
    if values.size == 0:
        return floor
    median = float(np.median(values))
    mad = float(np.median(np.abs(values - median)))
    return max(floor, median + sigma * 1.4826 * mad)


def structure_element(image: np.ndarray, config: DetectionConfig) -> np.ndarray:
    """Elliptical element sized to the wound scale we expect in this frame."""
    short_side = min(image.shape[:2])
    size = int(round(config.structure_scale * short_side))
    size = max(config.min_structure_px, min(config.max_structure_px, size))
    if size % 2 == 0:
        size += 1
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))


def wound_score(image: np.ndarray, skin: np.ndarray, config: DetectionConfig) -> np.ndarray:
    """Compact excess redness plus a weighted compact darkening, in CIELAB units.

    The local background comes from a morphological opening of the a* channel and
    a closing of L*: an opening deletes bright details smaller than the element
    and leaves a smooth ramp alone, so the shaded side of a limb and the edge
    against a red object stop scoring as wounds, which a Gaussian reference did
    not manage. The residual is a white top-hat on redness and a black top-hat on
    darkness.
    """
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB).astype(np.float32)
    lightness = lab[..., 0] * (100.0 / 255.0)
    red_green = lab[..., 1] - 128.0
    inside = skin > 0
    if inside.sum() == 0:
        raise NoSkinFoundError(
            "no skin-coloured region found; the detector expects the arm to fill "
            "much of the frame, so try --detector model or a tighter crop"
        )
    element = structure_element(image, config)
    red_background = cv2.morphologyEx(red_green, cv2.MORPH_OPEN, element)
    light_background = cv2.morphologyEx(lightness, cv2.MORPH_CLOSE, element)
    return np.clip(red_green - red_background, 0.0, None) + config.darkness_weight * np.clip(
        light_background - lightness, 0.0, None
    )


def detect_wound(
    image: np.ndarray,
    config: DetectionConfig,
    gates: GateConfig,
) -> Detection:
    """Find the wound-like region, or raise with what was actually tried."""
    smoothed = cv2.bilateralFilter(image, 7, 40, 40)
    skin = skin_mask(smoothed, config)
    skin_fraction = float((skin > 0).mean())
    if skin_fraction < config.min_skin_fraction:
        raise NoSkinFoundError(
            f"only {skin_fraction:.1%} of the frame reads as skin; the detector needs "
            "the arm to fill more of the photo"
        )
    score = wound_score(smoothed, skin, config)

    # The search runs over the limb, not over the whole frame: the wound itself is
    # not skin-coloured, so the region is the filled arm, grown a little to take in
    # a wound that reaches the silhouette.
    limb = arm_region(skin)
    kernel = np.ones((2 * config.skin_dilate_px + 1,) * 2, np.uint8)
    search_region = cv2.dilate(limb, kernel)

    threshold = robust_threshold(score[limb > 0], config.threshold_sigma, config.min_score)
    candidate = ((score >= threshold) & (search_region > 0)).astype(np.uint8)
    # A 3px open removes freckles and hairs without breaking a thin laceration;
    # the close afterwards reconnects a scratch that the open split.
    candidate = cv2.morphologyEx(candidate, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    candidate = cv2.morphologyEx(candidate, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))

    count, labels, stats, _ = cv2.connectedComponentsWithStats(candidate, connectivity=8)
    best: tuple[float, int] | None = None
    closest_reason = "nothing stood out above the score threshold at all"
    closest_area = -1.0
    for label in range(1, count):
        blob = (labels == label).astype(np.uint8)
        area = float(stats[label, cv2.CC_STAT_AREA])
        if area < 32:
            continue
        verdict = evaluate_candidate(smoothed, blob, skin, gates)
        if not verdict.passed:
            if area > closest_area:
                closest_area = area
                closest_reason = verdict.reason
            continue
        strength = float(score[blob > 0].mean())
        weight = area * strength
        if best is None or weight > best[0]:
            best = (weight, label)

    if best is None:
        raise NoWoundFoundError(
            f"no wound found: the best candidate was rejected because {closest_reason}. "
            "Try --detector model, a tighter crop on the wound, or loosen the gate flags."
        )

    mask = fill_holes(largest_component((labels == best[1]).astype(np.uint8)))
    ys, xs = np.nonzero(mask)
    box = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
    return Detection(
        box=box,
        coarse_mask=mask * 255,
        score=score,
        source="color",
        arm_width_px=arm_width_px(skin),
        limb_mask=arm_region(skin),
    )
