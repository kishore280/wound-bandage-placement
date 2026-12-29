"""Geometry: measuring the wound and fitting the dressing to the frame."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from wound_bandage.config import PlacementConfig
from wound_bandage.errors import EmptyMaskError, PlacementOutOfBoundsError
from wound_bandage.geometry import (
    Placement,
    WoundGeometry,
    fit_inside,
    measure_wound,
    millimetres_per_pixel,
    placement_mask,
    plan_placement,
    rect_corners,
)


def _rotated_rect_mask(shape, centre, size, angle) -> np.ndarray:
    mask = np.zeros(shape, np.uint8)
    box = cv2.boxPoints((centre, size, angle))
    cv2.fillConvexPoly(mask, np.int32(np.round(box)), 255)
    return mask


def test_measure_wound_recovers_centre_size_and_angle():
    mask = _rotated_rect_mask((400, 400), (200, 180), (160, 60), 30)
    geometry = measure_wound(mask)
    assert geometry.center[0] == pytest.approx(200, abs=2)
    assert geometry.center[1] == pytest.approx(180, abs=2)
    assert geometry.length == pytest.approx(160, abs=3)
    assert geometry.width == pytest.approx(60, abs=3)
    assert geometry.angle_deg == pytest.approx(30, abs=2)


def test_measure_wound_normalises_so_length_is_the_long_side():
    mask = _rotated_rect_mask((300, 300), (150, 150), (40, 140), 0)
    geometry = measure_wound(mask)
    assert geometry.length >= geometry.width
    assert geometry.length == pytest.approx(140, abs=3)


def test_measure_wound_raises_on_empty_mask():
    with pytest.raises(EmptyMaskError):
        measure_wound(np.zeros((50, 50), np.uint8))


def test_rect_corners_are_ordered_far_edge_first():
    corners = rect_corners((100, 100), 80, 20, 0)
    assert corners.shape == (4, 2)
    assert corners[0].tolist() == pytest.approx([60, 90])
    assert corners[1].tolist() == pytest.approx([140, 90])
    assert corners[2].tolist() == pytest.approx([140, 110])


def test_plan_placement_covers_the_wound_and_keeps_a_dressing_aspect():
    config = PlacementConfig()
    geometry = WoundGeometry(center=(200.0, 200.0), length=100.0, width=40.0, angle_deg=20.0)
    placement = plan_placement(geometry, config, (600, 800), arm_width_px=400)
    assert placement.length >= geometry.length * config.min_cover_factor - 1e-6
    assert placement.length <= geometry.length * config.max_cover_factor + 1e-6
    assert placement.width >= geometry.width * config.min_width_factor - 1e-6
    assert placement.angle_deg == pytest.approx(20.0, abs=1e-6)


def test_plan_placement_caps_the_size_to_the_frame():
    config = PlacementConfig()
    geometry = WoundGeometry(center=(150.0, 150.0), length=400.0, width=300.0, angle_deg=0.0)
    placement = plan_placement(geometry, config, (300, 300), arm_width_px=200)
    assert placement.length <= config.max_image_fraction * 300 + 1e-6


def test_millimetres_per_pixel_uses_the_limb_width():
    config = PlacementConfig()
    assert millimetres_per_pixel(400, config) == pytest.approx(
        config.assumed_limb_width_mm / 400
    )
    assert millimetres_per_pixel(0, config) == 0.0


def test_fit_inside_moves_a_placement_off_the_edge():
    placement = plan_placement(
        WoundGeometry(center=(6.0, 6.0), length=60.0, width=24.0, angle_deg=0.0),
        PlacementConfig(),
        (200, 200),
        arm_width_px=100,
    )
    fitted = fit_inside(placement, (200, 200), margin=6)
    assert fitted.corners[:, 0].min() >= 5.5
    assert fitted.corners[:, 1].min() >= 5.5


def test_fit_inside_raises_when_nothing_fits():
    # Built directly rather than planned: plan_placement would clamp it to the frame.
    placement = Placement(
        center=(50.0, 50.0),
        length=4000.0,
        width=1000.0,
        angle_deg=0.0,
        corners=rect_corners((50.0, 50.0), 4000.0, 1000.0, 0.0),
    )
    with pytest.raises(PlacementOutOfBoundsError):
        fit_inside(placement, (100, 100), margin=6)


def test_placement_mask_matches_the_rectangle_area():
    placement = plan_placement(
        WoundGeometry(center=(100.0, 100.0), length=80.0, width=40.0, angle_deg=0.0),
        PlacementConfig(),
        (300, 300),
        arm_width_px=100,
    )
    mask = placement_mask(placement, (300, 300))
    expected = placement.length * placement.width
    assert mask.sum() / 255 == pytest.approx(expected, rel=0.05)
