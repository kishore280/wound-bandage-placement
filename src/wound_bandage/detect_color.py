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
from .gates import GateResult, evaluate_candidate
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


@dataclass(frozen=True)
class Diagnosis:
    """Why detection succeeded or failed, in the numbers the gates use.

    :func:`detect_wound` reports a failure as one sentence. That is the right
    thing for a user and the wrong thing for a test report, which needs the
    measurement behind the rejection: which gate fired, on what number, and on
    which candidate. This carries the same scan without raising, so a miss can
    be attributed to a gate rather than to "no wound found".
    """

    skin_fraction: float
    threshold: float
    candidate_count: int
    # The strongest candidate the scan found, whether or not it was accepted.
    best: GateResult | None
    accepted: bool
    failure: str  # "", "no_skin" or "no_candidate"
    message: str
    # The largest rejected candidate, so a report can say whether the gate
    # turned away the real wound or something that was never the wound.
    candidate_mask: np.ndarray | None = None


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
    height, width = binary.shape[:2]
    # A skin mask with no background at all has no distance transform: OpenCV
    # returns a sentinel so large that doubling it overflows, which then feeds an
    # infinite limb width into the millimetre sizing. The limb fills the frame in
    # that case, so the frame is the measurement.
    if int(binary.min()) > 0:
        return float(min(height, width))
    distance = cv2.distanceTransform(binary, cv2.DIST_L2, 5)
    # A limb cropped by the frame edge has no nearest zero on that side, so the
    # widest circle can be wider than the photograph. The frame's diagonal bounds
    # it: nothing inside a photograph is wider than that.
    return float(min(2.0 * float(distance.max()), float(np.hypot(height, width))))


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
            "much of the frame, so try a tighter crop or a photo where the limb "
            "fills less of it"
        )
    element = structure_element(image, config)
    red_background = cv2.morphologyEx(red_green, cv2.MORPH_OPEN, element)
    light_background = cv2.morphologyEx(lightness, cv2.MORPH_CLOSE, element)
    return np.clip(red_green - red_background, 0.0, None) + config.darkness_weight * np.clip(
        light_background - lightness, 0.0, None
    )


@dataclass(frozen=True)
class _Scan:
    """One pass of the detector, before anything is raised or accepted."""

    smoothed: np.ndarray
    skin: np.ndarray
    skin_fraction: float
    threshold: float
    labels: np.ndarray
    best_label: int | None
    accepted_verdict: GateResult | None
    closest_verdict: GateResult | None
    closest_mask: np.ndarray | None
    closest_reason: str
    candidate_count: int
    score: np.ndarray
    limb: np.ndarray


def _scan(image: np.ndarray, config: DetectionConfig, gates: GateConfig) -> _Scan:
    """Skin, score, threshold, candidate blobs and the gate verdict on each.

    Shared by :func:`detect_wound`, which raises on a miss, and
    :func:`diagnose_wound`, which reports the numbers behind the miss.
    """
    smoothed = cv2.bilateralFilter(image, 7, 40, 40)
    skin = skin_mask(smoothed, config)
    skin_fraction = float((skin > 0).mean())
    if skin_fraction < config.min_skin_fraction:
        empty = np.zeros(image.shape[:2], np.float32)
        return _Scan(
            smoothed=smoothed,
            skin=skin,
            skin_fraction=skin_fraction,
            threshold=float("nan"),
            labels=np.zeros(image.shape[:2], np.int32),
            best_label=None,
            accepted_verdict=None,
            closest_verdict=None,
            closest_mask=None,
            closest_reason="",
            candidate_count=0,
            score=empty,
            limb=skin,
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
    best_verdict: GateResult | None = None
    closest_reason = "nothing stood out above the score threshold at all"
    closest_area = -1.0
    closest_verdict: GateResult | None = None
    closest_mask: np.ndarray | None = None
    seen = 0
    for label in range(1, count):
        blob = (labels == label).astype(np.uint8)
        area = float(stats[label, cv2.CC_STAT_AREA])
        if area < 32:
            continue
        seen += 1
        verdict = evaluate_candidate(smoothed, blob, skin, gates)
        if not verdict.passed:
            if area > closest_area:
                closest_area = area
                closest_reason = verdict.reason
                closest_verdict = verdict
                closest_mask = blob
            continue
        strength = float(score[blob > 0].mean())
        weight = area * strength
        if best is None or weight > best[0]:
            best = (weight, label)
            best_verdict = verdict

    return _Scan(
        smoothed=smoothed,
        skin=skin,
        skin_fraction=skin_fraction,
        threshold=threshold,
        labels=labels,
        best_label=None if best is None else int(best[1]),
        accepted_verdict=best_verdict,
        closest_verdict=closest_verdict,
        closest_mask=closest_mask,
        closest_reason=closest_reason,
        candidate_count=seen,
        score=score,
        limb=limb,
    )


def detect_wound(
    image: np.ndarray,
    config: DetectionConfig,
    gates: GateConfig,
) -> Detection:
    """Find the wound-like region, or raise with what was actually tried."""
    scan = _scan(image, config, gates)
    if scan.skin_fraction < config.min_skin_fraction:
        raise NoSkinFoundError(
            f"only {scan.skin_fraction:.1%} of the frame reads as skin; the detector needs "
            "the arm to fill more of the photo"
        )
    if scan.best_label is None:
        raise NoWoundFoundError(
            f"no wound found: the best candidate was rejected because {scan.closest_reason}. "
            "Try a tighter crop on the wound, or the default detector."
        )

    mask = fill_holes(largest_component((scan.labels == scan.best_label).astype(np.uint8)))
    ys, xs = np.nonzero(mask)
    box = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
    return Detection(
        box=box,
        coarse_mask=mask * 255,
        score=scan.score,
        source="color",
        arm_width_px=arm_width_px(scan.skin),
        limb_mask=arm_region(scan.skin),
    )


def diagnose_wound(
    image: np.ndarray,
    config: DetectionConfig,
    gates: GateConfig,
) -> Diagnosis:
    """The same scan as :func:`detect_wound`, reported instead of raised.

    A test report needs to say which gate rejected a photo and on what number.
    The detector's own error message says it in prose; this returns the
    measurements, so a miss can be attributed to a specific limit.
    """
    scan = _scan(image, config, gates)
    if scan.skin_fraction < config.min_skin_fraction:
        return Diagnosis(
            skin_fraction=scan.skin_fraction,
            threshold=scan.threshold,
            candidate_count=0,
            best=None,
            accepted=False,
            failure="no_skin",
            message=(
                f"only {scan.skin_fraction:.1%} of the frame reads as skin, below the "
                f"{config.min_skin_fraction:.1%} floor"
            ),
        )
    if scan.best_label is None:
        best = scan.closest_verdict
        failure = "no_candidate" if best is None else "gate"
        return Diagnosis(
            skin_fraction=scan.skin_fraction,
            threshold=scan.threshold,
            candidate_count=scan.candidate_count,
            best=best,
            accepted=False,
            failure=failure,
            message=(
                "no candidate survived the score threshold"
                if best is None
                else scan.closest_reason
            ),
            candidate_mask=scan.closest_mask,
        )
    return Diagnosis(
        skin_fraction=scan.skin_fraction,
        threshold=scan.threshold,
        candidate_count=scan.candidate_count,
        best=scan.accepted_verdict,
        accepted=True,
        failure="",
        message="",
    )
