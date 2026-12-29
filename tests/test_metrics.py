"""The numbers that go in the report."""

from __future__ import annotations

import numpy as np
import pytest

from wound_bandage.metrics import (
    ciede2000,
    realism_metrics,
    area_error,
    coverage_index,
    dice,
    iou,
    placement_metrics,
    segmentation_metrics,
)


def _square(shape, y0, y1, x0, x1):
    mask = np.zeros(shape, np.uint8)
    mask[y0:y1, x0:x1] = 1
    return mask


def test_dice_and_iou_on_known_overlap():
    a = _square((10, 10), 0, 4, 0, 4)
    b = _square((10, 10), 2, 6, 2, 6)
    assert dice(a, b) == pytest.approx(2 * 4 / 32)
    assert iou(a, b) == pytest.approx(4 / 28)


def test_dice_and_iou_of_identical_masks_are_one():
    a = _square((10, 10), 0, 5, 0, 5)
    assert dice(a, a) == 1.0
    assert iou(a, a) == 1.0


def test_dice_of_two_empty_masks_is_one():
    empty = np.zeros((5, 5), np.uint8)
    assert dice(empty, empty) == 1.0
    assert iou(empty, empty) == 1.0


def test_area_error_is_relative_to_the_reference():
    reference = _square((10, 10), 0, 4, 0, 4)
    predicted = _square((10, 10), 0, 4, 0, 6)
    assert area_error(predicted, reference) == pytest.approx(0.5)


def test_area_error_penalises_predicting_nothing():
    reference = _square((10, 10), 0, 4, 0, 4)
    assert area_error(np.zeros((10, 10), np.uint8), reference) == pytest.approx(1.0)


def test_coverage_index_weights_exposed_wound_three_times():
    index = coverage_index(exposed_px=10, over_px=10, wound_px=100)
    assert index == pytest.approx((3 * 10 + 10) / 100)


def test_coverage_index_rejects_an_empty_wound():
    with pytest.raises(ValueError):
        coverage_index(exposed_px=0, over_px=0, wound_px=0)


def test_placement_metrics_counts_exposed_and_over_covered():
    wound = _square((20, 20), 5, 10, 5, 10)
    bandage = _square((20, 20), 6, 12, 6, 12)
    metrics = placement_metrics(wound, bandage)
    assert metrics.wound_px == 25
    assert metrics.covered_px == 16
    assert metrics.exposed_px == 9
    assert metrics.over_px == 20
    assert metrics.exposed_fraction == pytest.approx(9 / 25)
    assert metrics.coverage_index == pytest.approx((3 * 9 + 20) / 25)


def test_segmentation_metrics_bundles_the_three_numbers():
    a = _square((10, 10), 0, 4, 0, 4)
    b = _square((10, 10), 2, 6, 2, 6)
    bundle = segmentation_metrics(a, b)
    assert bundle.dice == pytest.approx(dice(a, b))
    assert bundle.iou == pytest.approx(iou(a, b))
    assert bundle.area_error == pytest.approx(0.0)


def test_ciede2000_matches_published_pairs():
    """Three pairs from the Sharma et al. test data for CIEDE2000."""
    reference = np.array([50.0, 0.0, -82.7485])
    assert ciede2000(np.array([50.0, 2.6772, -79.7751]), reference) == pytest.approx(
        2.0425, abs=1e-3
    )
    assert ciede2000(np.array([50.0, 3.1571, -77.2803]), reference) == pytest.approx(
        2.8615, abs=1e-3
    )
    assert ciede2000(np.array([50.0, 2.8361, -74.0200]), reference) == pytest.approx(
        3.4412, abs=1e-3
    )


def test_realism_metrics_on_a_flat_image():
    rng = np.random.default_rng(5)
    image = np.clip(np.full((120, 160, 3), 170.0) + rng.normal(0, 4, (120, 160, 3)), 0, 255)
    image = image.astype(np.uint8)
    footprint = np.zeros((120, 160), np.uint8)
    footprint[40:80, 50:110] = 255
    ring = np.zeros((120, 160), np.uint8)
    ring[20:100, 30:130] = 255
    ring[footprint > 0] = 0
    metrics = realism_metrics(image, footprint, ring)
    assert metrics.seam_delta_e00 < 1.0
    assert 0.0 < metrics.boundary_gradient_ratio < 5.0
    assert 0.2 < metrics.noise_sigma_ratio < 3.0
