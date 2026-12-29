"""Turning a detected region into one clean wound mask."""

from __future__ import annotations

from typing import Sequence

import cv2
import numpy as np

from .config import MaskConfig
from .errors import EmptyMaskError


def largest_component(mask: np.ndarray) -> np.ndarray:
    """Keep only the biggest connected blob of a binary mask."""
    binary = (np.asarray(mask) > 0).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if count <= 1:
        return np.zeros_like(binary)
    biggest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return (labels == biggest).astype(np.uint8)


def fill_holes(mask: np.ndarray) -> np.ndarray:
    """Fill enclosed holes so a ring-shaped wound becomes a solid region."""
    binary = (np.asarray(mask) > 0).astype(np.uint8)
    height, width = binary.shape[:2]
    padded = cv2.copyMakeBorder(binary, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    flood = padded.copy()
    flood_mask = np.zeros((padded.shape[0] + 2, padded.shape[1] + 2), np.uint8)
    cv2.floodFill(flood, flood_mask, (0, 0), 1)
    holes = (flood == 0).astype(np.uint8)
    filled = np.clip(padded + holes, 0, 1)
    return filled[1:-1, 1:-1]


def grow_box(
    box: Sequence[int], shape: tuple[int, int], fraction: float
) -> tuple[int, int, int, int]:
    """Expand a box by ``fraction`` of its own size on every side, clipped to the image."""
    x0, y0, x1, y1 = (int(v) for v in box)
    width, height = x1 - x0, y1 - y0
    pad_x = int(round(width * fraction))
    pad_y = int(round(height * fraction))
    image_h, image_w = shape[:2]
    return (
        max(0, x0 - pad_x),
        max(0, y0 - pad_y),
        min(image_w, x1 + pad_x),
        min(image_h, y1 + pad_y),
    )


def distance_peak(region: np.ndarray) -> tuple[int, int]:
    """Point furthest from the region's boundary.

    The centroid of a curved wound can fall outside the wound; the deepest point
    of the distance transform cannot. That is why it seeds the refinement.
    """
    binary = (np.asarray(region) > 0).astype(np.uint8)
    if binary.sum() == 0:
        raise EmptyMaskError("cannot pick a seed point inside an empty region")
    distance = cv2.distanceTransform(binary, cv2.DIST_L2, 5)
    _, _, _, peak = cv2.minMaxLoc(distance)
    return int(peak[0]), int(peak[1])


def refine_mask(
    image: np.ndarray,
    box: Sequence[int],
    config: MaskConfig,
    seed_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Refine the wound boundary inside a grown box with GrabCut.

    ``seed_mask`` is the detector's rough guess. When it is missing the box is
    treated as probable foreground and the box border as background, which is the
    same prior a box-only detector would hand over.
    """
    grown = grow_box(box, image.shape[:2], config.box_growth)
    x0, y0, x1, y1 = grown
    if x1 - x0 < 8 or y1 - y0 < 8:
        raise EmptyMaskError(f"the detection box is only {x1 - x0}x{y1 - y0}px")
    crop = image[y0:y1, x0:x1].copy()

    grabcut_mask = np.full(crop.shape[:2], cv2.GC_PR_BGD, dtype=np.uint8)
    if seed_mask is not None:
        seed = (seed_mask[y0:y1, x0:x1] > 0).astype(np.uint8)
        if seed.sum() == 0:
            seed = np.zeros(crop.shape[:2], np.uint8)
            seed[crop.shape[0] // 4 : 3 * crop.shape[0] // 4, crop.shape[1] // 4 : 3 * crop.shape[1] // 4] = 1
        probable = cv2.dilate(seed, np.ones((5, 5), np.uint8))
        definite = cv2.erode(seed, np.ones((3, 3), np.uint8))
        grabcut_mask[probable > 0] = cv2.GC_PR_FGD
        grabcut_mask[definite > 0] = cv2.GC_FGD
    else:
        inner = np.zeros(crop.shape[:2], np.uint8)
        inner[
            crop.shape[0] // 4 : 3 * crop.shape[0] // 4,
            crop.shape[1] // 4 : 3 * crop.shape[1] // 4,
        ] = 1
        grabcut_mask[inner > 0] = cv2.GC_PR_FGD

    border = 2
    grabcut_mask[:border, :] = cv2.GC_BGD
    grabcut_mask[-border:, :] = cv2.GC_BGD
    grabcut_mask[:, :border] = cv2.GC_BGD
    grabcut_mask[:, -border:] = cv2.GC_BGD

    cv2.grabCut(
        crop,
        grabcut_mask,
        None,
        np.zeros((1, 65), np.float64),
        np.zeros((1, 65), np.float64),
        config.grabcut_iterations,
        cv2.GC_INIT_WITH_MASK,
    )
    foreground = np.where(
        (grabcut_mask == cv2.GC_FGD) | (grabcut_mask == cv2.GC_PR_FGD), 1, 0
    ).astype(np.uint8)

    full = np.zeros(image.shape[:2], np.uint8)
    full[y0:y1, x0:x1] = foreground
    full = cv2.morphologyEx(
        full, cv2.MORPH_OPEN, np.ones((config.open_kernel, config.open_kernel), np.uint8)
    )
    full = cv2.morphologyEx(
        full, cv2.MORPH_CLOSE, np.ones((config.close_kernel, config.close_kernel), np.uint8)
    )
    full = fill_holes(largest_component(full))
    if full.sum() == 0:
        raise EmptyMaskError(
            "refinement left an empty mask; the detected region was too weak to segment"
        )
    ys, xs = np.nonzero(full)
    refined_box = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
    return full * 255, refined_box
