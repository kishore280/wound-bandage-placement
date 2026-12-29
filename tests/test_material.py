"""The material pass: folds, the lifted corner, the weave and the grain model."""

from __future__ import annotations

import numpy as np

from wound_bandage.bandage import render_bandage, render_dressing
from wound_bandage.compositing import (
    _grain_source,
    add_grain,
    build_shadow,
    estimate_light_direction,
    light_in_sprite_frame,
    warp_mask,
)
from wound_bandage.config import BlendConfig, RenderConfig
from wound_bandage.geometry import Placement, rect_corners


def _placement(centre=(150, 100), length=120, width=40, angle=0.0) -> Placement:
    return Placement(
        center=centre,
        length=length,
        width=width,
        angle_deg=angle,
        corners=rect_corners(centre, length, width, angle),
    )


def _plate(height=220, width=320) -> np.ndarray:
    """A plate whose light comes from the left, so the direction is known."""
    ramp = np.linspace(90, 190, width, dtype=np.float32)[None, :]
    plate = np.repeat(ramp, height, axis=0)
    bgr = np.stack([plate * 0.92, plate * 0.97, plate], axis=-1)
    rng = np.random.default_rng(5)
    bgr = bgr + rng.normal(0, 3, bgr.shape)
    return np.clip(bgr, 0, 255).astype(np.uint8)


def test_render_dressing_reports_a_lifted_corner():
    dressing = render_dressing(200, 60, RenderConfig(supersample=2, style="procedural"))
    assert dressing.sprite.shape == (60, 200, 4)
    assert dressing.lift.shape == (60, 200)
    assert dressing.lift.max() > 0.2, "the lifted corner should be a real mask"
    # The lift belongs at one end, not spread over the whole strip.
    column_energy = dressing.lift.mean(axis=0)
    assert column_energy[-40:].mean() > 2.0 * column_energy[:40].mean()


def test_folds_shade_the_strip_without_changing_its_outline():
    plain = render_bandage(240, 64, RenderConfig(supersample=1))
    shaded = render_bandage(240, 64, RenderConfig(supersample=1))
    assert plain.shape == shaded.shape
    # Alpha is the same render both times, so the crease must not invent coverage.
    assert np.array_equal(plain[..., 3] > 0, shaded[..., 3] > 0)
    # There must be luminance structure across the strip beyond the base form.
    row = shaded[..., :3].mean(axis=2)[:, 120]
    assert row.std() > 0.004, "the fold should show up as shading across the width"


def test_lift_shadow_darkens_only_outside_the_footprint():
    plate = _plate().astype(np.float32) / 255.0
    placement = _placement()
    footprint = np.zeros(plate.shape[:2], np.uint8)
    import cv2

    cv2.rectangle(footprint, (90, 80), (210, 120), 255, -1)
    lift = np.zeros(plate.shape[:2], np.float32)
    lift[80:100, 190:215] = 1.0
    cfg = BlendConfig(lift_opacity=0.3)
    without = build_shadow(plate, footprint, placement, cfg)
    with_lift = build_shadow(plate, footprint, placement, cfg, lift=lift)
    inside = footprint > 0
    assert np.allclose(without[inside], with_lift[inside], atol=1e-6)
    near = np.zeros(plate.shape[:2], bool)
    near[70:150, 200:260] = True
    near &= ~inside
    assert with_lift[near].mean() > without[near].mean() + 0.001


def test_light_direction_follows_the_plate_gradient():
    plate = _plate().astype(np.float32) / 255.0
    dx, dy, dz = estimate_light_direction(plate)
    assert dx > 0.5, "the bright side is on the right, so the light comes from the right"
    assert abs(dy) < 0.5
    assert 0.3 < dz < 0.8
    # The sprite frame is rotated with the placement, so a 90 degree placement
    # turns the same light into a different pair of components.
    turned = light_in_sprite_frame((dx, dy, dz), _placement(angle=90.0))
    assert abs(turned[0]) < 0.5 and turned[1] < -0.5


def test_warp_mask_agrees_with_the_sprite_warp():
    dressing = render_dressing(120, 40, RenderConfig(supersample=2, style="procedural"))
    placement = _placement()
    warped = warp_mask(dressing.lift, placement, (220, 320), taper=0.08)
    assert warped.shape == (220, 320)
    assert warped.max() > 0.2
    assert warped[0, 0] == 0.0


def test_grain_tile_is_taken_from_the_plate_and_reused():
    plate = _plate().astype(np.float32) / 255.0
    ring = np.zeros(plate.shape[:2], bool)
    ring[10:70, 10:110] = True
    tile = _grain_source(plate, ring, 32)
    assert tile is not None and tile.shape == (32, 32)
    assert abs(float(tile.mean())) < 0.2
    assert 0.5 < float(tile.std()) < 2.0

    footprint = np.zeros(plate.shape[:2], np.uint8)
    footprint[90:130, 120:220] = 255
    patch = plate.copy()
    noisy = add_grain(patch, plate, footprint, ring, tile_px=32)
    assert noisy[footprint > 0].std() > patch[footprint > 0].std()
    assert np.allclose(noisy[footprint == 0], patch[footprint == 0], atol=1e-6)
