"""Plausibility checks a candidate wound has to pass before anything is placed.

The detector will happily hand back the shadow along the edge of an arm or a red
object beside it. These gates are what stop that becoming a band-aid on the
wrong thing, and each rejection carries the number that failed so the message
can say why.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .config import GateConfig


@dataclass(frozen=True)
class GateResult:
    """One candidate's measurements and the first limit it broke."""

    passed: bool
    area_fraction: float
    red_excess: float
    solidity: float
    skin_border_overlap: float
    touches_frame: bool
    reason: str


def _ring(mask: np.ndarray, width: int) -> np.ndarray:
    kernel = np.ones((2 * width + 1, 2 * width + 1), np.uint8)
    return (cv2.dilate(mask, kernel) > 0) & ~(mask > 0)


def evaluate_candidate(
    image: np.ndarray,
    mask: np.ndarray,
    skin: np.ndarray,
    config: GateConfig,
) -> GateResult:
    """Measure one candidate and say which limit, if any, it breaks."""
    binary = (mask > 0).astype(np.uint8)
    total = float(image.shape[0] * image.shape[1])
    area_fraction = float(binary.sum()) / total

    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB).astype(np.float32)
    red = lab[..., 1] - 128.0
    ring = _ring(binary, config.ring_width_px)
    if ring.sum() == 0:
        red_excess = 0.0
    else:
        red_excess = float(red[binary > 0].mean() - red[ring].mean())

    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contour = max(contours, key=cv2.contourArea) if contours else None
    hull_area = cv2.contourArea(cv2.convexHull(contour)) if contour is not None else 0.0
    solidity = float(binary.sum() / hull_area) if hull_area > 0 else 0.0

    # How much of the candidate sits against non-skin: an arm edge or the frame
    # border, which is where the false positives come from.
    border = np.zeros_like(binary)
    border[: config.border_px, :] = 1
    border[-config.border_px :, :] = 1
    border[:, : config.border_px] = 1
    border[:, -config.border_px :] = 1
    off_skin = cv2.dilate((skin == 0).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    touching = ((border > 0) | off_skin) & (binary > 0)
    overlap = float(touching.sum() / max(binary.sum(), 1))
    ys, xs = np.nonzero(binary)
    touches_frame = bool(
        xs.min() < config.border_px
        or ys.min() < config.border_px
        or xs.max() >= image.shape[1] - config.border_px
        or ys.max() >= image.shape[0] - config.border_px
    )

    reason = ""
    if config.reject_frame_touch and touches_frame:
        reason = "it runs into the frame edge, so it is a shadow or a crop artefact rather than a wound"
    elif int(binary.sum()) < config.min_absolute_area_px:
        reason = f"only {int(binary.sum())}px, under the {config.min_absolute_area_px}px minimum"
    elif area_fraction < config.min_area_fraction:
        reason = f"area {area_fraction:.2%} is below the {config.min_area_fraction:.1%} floor"
    elif area_fraction > config.max_area_fraction:
        reason = f"area {area_fraction:.1%} is above the {config.max_area_fraction:.0%} ceiling"
    elif red_excess < config.min_red_excess:
        reason = (
            f"it is only {red_excess:.1f} a* units redder than the skin around it, "
            f"below the {config.min_red_excess:.1f} needed"
        )
    elif solidity < config.min_solidity:
        reason = f"solidity {solidity:.2f} is below {config.min_solidity:.2f}, so it is not one blob"
    elif overlap > config.max_skin_border_overlap:
        reason = (
            f"{overlap:.0%} of it sits against the frame or non-skin pixels, so it is an "
            "edge rather than a wound"
        )

    return GateResult(
        passed=not reason,
        area_fraction=area_fraction,
        red_excess=red_excess,
        solidity=solidity,
        skin_border_overlap=overlap,
        touches_frame=touches_frame,
        reason=reason,
    )
