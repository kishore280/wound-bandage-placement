"""The seeded path: a tap finds the boundary, and a tap on clean skin refuses."""

from __future__ import annotations

import numpy as np
import pytest

from wound_bandage.config import DetectionConfig, Settings
from wound_bandage.errors import NoWoundFoundError
from wound_bandage.pipeline import _seeds_at_output_scale
from wound_bandage.seed import (
    MIN_SEED_DELTA_E,
    _ciede2000,
    _nearest_component,
    _window,
    seeded_wound_mask,
)


def _skin(height=200, width=200) -> np.ndarray:
    """Flat skin-coloured BGR, with a little grain so nothing is degenerate."""
    rng = np.random.default_rng(3)
    image = np.zeros((height, width, 3), np.uint8)
    image[:] = (140, 160, 205)
    noise = rng.normal(0, 2.0, image.shape)
    return np.clip(image.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def _with_blob(centre=(100, 100), radius=7) -> np.ndarray:
    import cv2

    image = _skin()
    cv2.circle(image, centre, radius, (40, 45, 110), -1)  # a dark red lesion
    return image


@pytest.fixture
def blind_model(monkeypatch):
    """Make the segmentation model return nothing, so the refinement path is tested."""

    def _no_wound(crop, config):
        return np.zeros(crop.shape[:2], np.float32)

    monkeypatch.setattr("wound_bandage.seed._pass", _no_wound)
    # The default detector is WoundTrace, so the seeded path asks it too.
    monkeypatch.setattr("wound_bandage.seed.wound_probability_trace", _no_wound)


def test_a_seed_on_a_lesion_produces_a_mask(blind_model):
    image = _with_blob()
    seeded = seeded_wound_mask(image, ((100, 100),), 10.0, DetectionConfig())
    assert seeded.source == "seeded-refinement"
    assert seeded.mask.sum() >= 16
    assert seeded.mask[100, 100] == 1
    assert seeded.delta_e > MIN_SEED_DELTA_E


def test_a_seed_on_clean_skin_refuses(blind_model):
    image = _skin()
    with pytest.raises(NoWoundFoundError):
        seeded_wound_mask(image, ((100, 100),), 10.0, DetectionConfig())


def test_a_seed_outside_the_photograph_is_an_error(blind_model):
    from wound_bandage.errors import ImplausibleMaskError

    image = _skin()
    with pytest.raises(ImplausibleMaskError, match="outside"):
        seeded_wound_mask(image, ((500, 500),), 10.0, DetectionConfig())


def test_the_window_is_bounded_by_the_frame():
    box = _window((100, 120), (5.0, 5.0), 30.0)
    assert box[0] >= 0 and box[1] >= 0
    assert box[2] <= 120 and box[3] <= 100
    assert box[2] - box[0] == box[3] - box[1]  # square


def test_the_nearest_component_accepts_a_near_tap():
    mask = np.zeros((60, 60), np.uint8)
    mask[20:30, 20:30] = 1
    near = _nearest_component(mask, (33, 25), radius=10.0)
    assert near.sum() == mask.sum()
    far = _nearest_component(mask, (55, 55), radius=5.0)
    assert far.sum() == 0


def test_ciede2000_is_zero_for_identical_colours():
    assert _ciede2000(np.array([50.0, 10.0, -5.0]), np.array([50.0, 10.0, -5.0])) == pytest.approx(0.0)


def test_seed_points_rescale_with_the_downscaled_image():
    """A seed read off a 1600px photo must travel to the 1400px working copy."""
    settings = Settings().with_overrides(
        detection=DetectionConfig(seed_points=((800.0, 400.0),), seed_radius_px=20.0)
    )
    scaled = _seeds_at_output_scale(settings, (900, 1600, 3), (788, 1400, 3))
    (x, y), = scaled.detection.seed_points
    assert x == pytest.approx(800.0 * 1400 / 1600)
    assert y == pytest.approx(400.0 * 1400 / 1600)
    assert scaled.detection.seed_radius_px == pytest.approx(20.0 * 1400 / 1600)


def test_seed_points_are_left_alone_when_there_is_no_downscale():
    settings = Settings().with_overrides(
        detection=DetectionConfig(seed_points=((10.0, 20.0),))
    )
    same = _seeds_at_output_scale(settings, (100, 100, 3), (100, 100, 3))
    assert same is settings
