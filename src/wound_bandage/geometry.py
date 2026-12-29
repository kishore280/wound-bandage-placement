"""Measuring the wound and planning where the band-aid sits.

The wound is reduced to its minimum-area rectangle: centre, long side, short side
and the angle of the long side. That is enough to size a band-aid and to lay it
along the wound without guessing.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from .config import PlacementConfig
from .errors import EmptyMaskError, PlacementOutOfBoundsError


@dataclass(frozen=True)
class WoundGeometry:
    """The wound's minimum-area rectangle in image coordinates."""

    center: tuple[float, float]
    length: float
    width: float
    angle_deg: float

    @property
    def aspect(self) -> float:
        return self.length / max(self.width, 1e-6)


@dataclass(frozen=True)
class Placement:
    """A rotated rectangle the band-aid will be warped onto."""

    center: tuple[float, float]
    length: float
    width: float
    angle_deg: float
    corners: np.ndarray

    def scaled(self, factor: float) -> "Placement":
        corners = self.center + (self.corners - self.center) * factor
        return Placement(
            center=self.center,
            length=self.length * factor,
            width=self.width * factor,
            angle_deg=self.angle_deg,
            corners=corners,
        )

    def moved(self, dx: float, dy: float) -> "Placement":
        return Placement(
            center=(self.center[0] + dx, self.center[1] + dy),
            length=self.length,
            width=self.width,
            angle_deg=self.angle_deg,
            corners=self.corners + np.array([dx, dy], dtype=np.float32),
        )

    def polygon(self) -> np.ndarray:
        return np.round(self.corners).astype(np.int32)


def rect_corners(
    center: tuple[float, float],
    length: float,
    width: float,
    angle_deg: float,
) -> np.ndarray:
    """Corners of a ``length`` by ``width`` rectangle rotated by ``angle_deg``.

    Order is far-left, far-right, near-right, near-left in the rectangle's own
    frame, so the far edge is always the first pair. The warping code relies on
    that order to taper the far edge only.
    """
    half_l, half_w = length / 2.0, width / 2.0
    local = np.array(
        [[-half_l, -half_w], [half_l, -half_w], [half_l, half_w], [-half_l, half_w]],
        dtype=np.float32,
    )
    theta = math.radians(angle_deg)
    rotation = np.array(
        [[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]],
        dtype=np.float32,
    )
    return local @ rotation.T + np.array(center, dtype=np.float32)


def measure_wound(mask: np.ndarray) -> WoundGeometry:
    """Fit the minimum-area rectangle around the largest blob in ``mask``."""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise EmptyMaskError("the wound mask is empty, so there is nothing to measure")
    contour = max(contours, key=cv2.contourArea)
    (cx, cy), (side_a, side_b), angle = cv2.minAreaRect(contour)
    # OpenCV has used both angle conventions across versions; normalise so the
    # first side is always the long one and the angle is in [0, 180).
    if side_a < side_b:
        side_a, side_b = side_b, side_a
        angle += 90.0
    return WoundGeometry(
        center=(float(cx), float(cy)),
        length=float(side_a),
        width=float(side_b),
        angle_deg=float(angle % 180.0),
    )


def millimetres_per_pixel(arm_width_px: float, config: PlacementConfig) -> float:
    """Millimetres per pixel, from the visible width of the limb.

    The photo carries no scale, so the limb's own width is the only ruler in it.
    A forearm is about 80 mm across where a dressing is applied; everything else
    is derived from that assumption, which the README states plainly.
    """
    if arm_width_px <= 0:
        return 0.0
    return config.assumed_limb_width_mm / arm_width_px


def plan_placement(
    geometry: WoundGeometry,
    config: PlacementConfig,
    image_shape: tuple[int, int],
    arm_width_px: float = 0.0,
) -> Placement:
    """Size the band-aid and lay it along the wound's long axis.

    The size starts from a real 72 x 19 mm strip converted with the limb-derived
    scale, then is clamped so it always covers the wound with a margin and never
    grows far past a strip that would look absurd next to it.
    """
    height, width = image_shape[:2]
    mm_per_px = millimetres_per_pixel(arm_width_px, config)
    physical_length = config.strip_length_mm / mm_per_px if mm_per_px > 0 else 0.0

    lower = max(config.min_length_px, geometry.length * config.min_cover_factor)
    upper = max(lower, geometry.length * config.max_cover_factor)
    if physical_length > 0:
        length = float(np.clip(physical_length, lower, upper))
    else:
        length = lower

    # The strip's own aspect ratio, widened when the wound is wider than that.
    bandage_width = length * (config.strip_width_mm / config.strip_length_mm)
    bandage_width = max(bandage_width, geometry.width * config.min_width_factor)

    longest_allowed = config.max_image_fraction * max(height, width)
    if arm_width_px > 0:
        # A dressing wider than the limb hangs off its edge, which reads as a
        # sticker on the photograph rather than a dressing on the arm.
        longest_allowed = min(longest_allowed, 0.85 * arm_width_px)
    if length > longest_allowed:
        shrink = longest_allowed / length
        length *= shrink
        bandage_width *= shrink

    angle = (geometry.angle_deg + config.rotation_offset_deg) % 180.0
    corners = rect_corners(geometry.center, length, bandage_width, angle)
    return Placement(
        center=geometry.center,
        length=length,
        width=bandage_width,
        angle_deg=angle,
        corners=corners,
    )


def fit_inside(
    placement: Placement,
    image_shape: tuple[int, int],
    margin: int = 4,
) -> Placement:
    """Shrink then nudge the band-aid until it sits fully inside the frame.

    Poisson blending and the shadow both need the band-aid away from the border.
    Shrinking first keeps the wound covered; the nudge only corrects what is left.
    """
    height, width = image_shape[:2]
    if height <= 2 * margin or width <= 2 * margin:
        raise PlacementOutOfBoundsError(
            f"the image is {width}x{height}, too small to keep a {margin}px border free"
        )
    for factor in (1.0, 0.92, 0.85, 0.78, 0.70, 0.62, 0.55):
        candidate = placement.scaled(factor)
        xs = candidate.corners[:, 0]
        ys = candidate.corners[:, 1]
        dx = 0.0
        dy = 0.0
        if xs.min() < margin:
            dx = margin - xs.min()
        elif xs.max() > width - margin:
            dx = (width - margin) - xs.max()
        if ys.min() < margin:
            dy = margin - ys.min()
        elif ys.max() > height - margin:
            dy = (height - margin) - ys.max()
        candidate = candidate.moved(dx, dy)
        xs = candidate.corners[:, 0]
        ys = candidate.corners[:, 1]
        if xs.min() >= margin - 0.5 and ys.min() >= margin - 0.5:
            if xs.max() <= width - margin + 0.5 and ys.max() <= height - margin + 0.5:
                return candidate
    raise PlacementOutOfBoundsError(
        "the wound sits so close to the frame edge that no band-aid fits inside it; "
        "crop the photo with the arm more centred, or lower --margin-px"
    )


def placement_mask(placement: Placement, image_shape: tuple[int, int]) -> np.ndarray:
    """Filled binary mask of the band-aid footprint."""
    mask = np.zeros(image_shape[:2], dtype=np.uint8)
    cv2.fillConvexPoly(mask, placement.polygon(), 255)
    return mask
