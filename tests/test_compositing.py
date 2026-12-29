"""Compositing maths: the stages that make a patch look placed rather than pasted."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from wound_bandage.bandage import render_bandage
from wound_bandage.compositing import (
    add_grain,
    build_shadow,
    composite,
    edge_extend,
    feathered_alpha,
    match_black_level,
    warp_bandage,
)
from wound_bandage.config import BlendConfig, RenderConfig
from wound_bandage.errors import PlacementOutOfBoundsError
from wound_bandage.geometry import Placement, rect_corners


def _plate(height=200, width=300, colour=(150, 170, 200)) -> np.ndarray:
    plate = np.full((height, width, 3), colour, np.uint8)
    rng = np.random.default_rng(3)
    noise = rng.normal(0, 6, plate.shape).astype(np.int16)
    return np.clip(plate.astype(np.int16) + noise, 0, 255).astype(np.uint8)


def _placement(centre=(150, 100), length=80, width=30) -> Placement:
    return Placement(
        center=centre,
        length=length,
        width=width,
        angle_deg=0.0,
        corners=rect_corners(centre, length, width, 0.0),
    )


def _footprint(shape, centre, length, width) -> np.ndarray:
    mask = np.zeros(shape, np.uint8)
    cv2.rectangle(
        mask,
        (int(centre[0] - length / 2), int(centre[1] - width / 2)),
        (int(centre[0] + length / 2), int(centre[1] + width / 2)),
        255,
        -1,
    )
    return mask


def test_feathered_alpha_is_solid_inside_and_zero_far_outside():
    footprint = _footprint((200, 300), (150, 100), 100, 40)
    alpha = feathered_alpha(footprint, BlendConfig())
    assert alpha[100, 150] == pytest.approx(1.0, abs=0.02)
    assert alpha[5, 5] == pytest.approx(0.0, abs=1e-6)
    assert 0.05 < alpha[80, 150] < 0.95


def test_feathered_alpha_rises_monotonically_across_the_edge():
    footprint = _footprint((200, 300), (150, 100), 100, 40)
    alpha = feathered_alpha(footprint, BlendConfig())
    column = alpha[70:96, 150]
    assert np.all(np.diff(column) >= -1e-6)
    assert column[0] < 0.05
    assert column[-1] > 0.9


def test_edge_extend_fills_the_rim_with_patch_colour():
    footprint = _footprint((200, 300), (150, 100), 100, 40)
    patch = np.zeros((200, 300, 3), np.float32)
    patch[footprint > 0] = (0.2, 0.3, 0.4)
    extended = edge_extend(patch, footprint, radius=4)
    just_outside = extended[100, 202]
    assert just_outside.tolist() == pytest.approx([0.2, 0.3, 0.4], abs=0.02)


def test_build_shadow_is_strongest_below_and_absent_far_away():
    plate = _plate()
    footprint = _footprint((200, 300), (150, 100), 100, 40)
    shadow = build_shadow(plate, footprint, _placement(), BlendConfig())
    assert shadow[118, 160] > 0.05
    assert shadow[2, 2] == pytest.approx(0.0, abs=1e-6)


def test_build_shadow_is_zero_when_every_pass_is_off():
    plate = _plate()
    footprint = _footprint((200, 300), (150, 100), 100, 40)
    config = BlendConfig(contact_opacity=0.0, cast_opacity=0.0, ambient_opacity=0.0)
    shadow = build_shadow(plate, footprint, _placement(), config)
    assert shadow.max() == pytest.approx(0.0)


def test_match_black_level_lifts_a_clean_patch_toward_a_hazy_plate():
    plate = _plate(colour=(120, 140, 175))
    footprint = _footprint((200, 300), (150, 100), 100, 40)
    ring = np.zeros_like(footprint)
    ring[40:160, 60:240] = 255
    ring[footprint > 0] = 0
    patch = np.zeros((200, 300, 3), np.float32)
    patch[footprint > 0] = 0.02
    lifted = match_black_level(patch, plate.astype(np.float32) / 255.0, footprint, ring > 0)
    assert lifted[footprint > 0].min() > patch[footprint > 0].min()


def test_add_grain_increases_local_variance():
    plate = _plate()
    footprint = _footprint((200, 300), (150, 100), 100, 40)
    ring = np.ones((200, 300), bool)
    ring[footprint > 0] = False
    patch = np.full((200, 300, 3), 0.6, np.float32)
    noisy = add_grain(patch, plate.astype(np.float32) / 255.0, footprint, ring)
    assert noisy[footprint > 0].std() > 0.0


def test_warp_bandage_puts_the_sprite_only_where_the_quad_is():
    sprite = render_bandage(80, 30, RenderConfig(supersample=2))
    warped = warp_bandage(sprite, _placement(), (200, 300), taper=0.08)
    assert warped.shape == (200, 300, 4)
    assert warped[10, 10, 3] == 0.0
    assert warped[100, 150, 3] > 0.5


def test_composite_leaves_far_pixels_untouched_and_changes_the_patch():
    plate = _plate()
    placement = _placement()
    sprite = render_bandage(placement.length, placement.width, RenderConfig(supersample=2))
    result = composite(plate, sprite, placement, BlendConfig())
    assert np.array_equal(result.image[0:4, 0:4], plate[0:4, 0:4])
    assert not np.array_equal(result.image[100, 150], plate[100, 150])


def test_composite_raises_when_the_patch_touches_the_frame():
    plate = _plate()
    placement = _placement(centre=(12, 12), length=40, width=16)
    sprite = render_bandage(placement.length, placement.width, RenderConfig(supersample=2))
    with pytest.raises(PlacementOutOfBoundsError):
        composite(plate, sprite, placement, BlendConfig())
