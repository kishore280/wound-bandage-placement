"""Rendering the band-aid itself.

The dressing is drawn, not photographed: a pill-shaped adhesive strip with a
woven pad in the middle and perforations along the wings. Drawing it means the
size and the aspect ratio follow the wound instead of being resampled from one
stock photo, and the alpha channel is known exactly, which the compositing step
depends on.
"""

from __future__ import annotations

import cv2
import numpy as np

from .config import RenderConfig


def _rounded_rect(shape: tuple[int, int], radius: int) -> np.ndarray:
    """Filled rounded rectangle mask."""
    height, width = shape
    mask = np.zeros((height, width), np.uint8)
    radius = int(max(1, min(radius, height // 2, width // 2)))
    cv2.rectangle(mask, (radius, 0), (width - radius - 1, height - 1), 255, -1)
    cv2.rectangle(mask, (0, radius), (width - 1, height - radius - 1), 255, -1)
    for cx, cy in (
        (radius, radius),
        (width - radius - 1, radius),
        (radius, height - radius - 1),
        (width - radius - 1, height - radius - 1),
    ):
        cv2.circle(mask, (cx, cy), radius, 255, -1)
    return mask


def render_bandage(length_px: int, width_px: int, config: RenderConfig) -> np.ndarray:
    """Draw an RGBA band-aid with its long axis horizontal.

    Returns float32 in [0, 1] with shape ``(width_px, length_px, 4)``. The render
    happens at ``config.supersample`` times the target size and is reduced with
    area averaging, which is what keeps the curved ends smooth at any size.
    """
    length_px = max(12, int(round(length_px)))
    width_px = max(8, int(round(width_px)))
    scale = max(1, int(config.supersample))
    length = length_px * scale
    width = width_px * scale

    sprite = np.zeros((width, length, 4), np.float32)
    body = _rounded_rect((width, length), width // 2)

    # A real dressing is pressed on by hand: its edges are not a perfect pill and
    # its material is not perfectly even. A couple of percent of low-frequency
    # variation along the strip is what stops the silhouette reading as vector art.
    columns = np.arange(length, dtype=np.float32)
    rows = np.arange(width, dtype=np.float32)[:, None]
    wobble = (
        1.0
        + 0.022 * np.sin(2.0 * np.pi * columns / length * 1.7 + 0.6)
        + 0.012 * np.sin(2.0 * np.pi * columns / length * 3.9 + 2.1)
    )
    half_width = (width / 2.0) * wobble
    inside = np.abs(rows - width / 2.0) <= half_width[None, :]
    body = np.where(inside, body, 0).astype(np.uint8)
    unevenness = 1.0 + 0.028 * np.sin(2.0 * np.pi * columns / length * 0.9 + 1.4)
    sprite[..., 0] = config.adhesive_color[2]
    sprite[..., 1] = config.adhesive_color[1]
    sprite[..., 2] = config.adhesive_color[0]
    sprite[..., :3] *= unevenness[None, :, None]
    sprite[..., 3] = (body > 0).astype(np.float32) * config.adhesive_alpha

    # Form shading across the strip: a dressing wrapped over a limb is brighter
    # down the middle and falls away at both long edges. Without this the patch
    # is a flat fill and reads as a sticker however well it is colour matched.
    # Kept deliberately weak: a strong across-width gradient reads as plastic. The
    # arm's own light, applied in compositing, should carry most of the shading.
    across = np.linspace(-1.0, 1.0, width, dtype=np.float32)[:, None]
    form = 1.02 - 0.07 * np.abs(across) ** 1.6
    sprite[..., :3] *= form[..., None]

    pad_length = int(length * config.pad_length_fraction)
    pad_width = int(width * config.pad_width_fraction)
    pad_mask = _rounded_rect((pad_width, pad_length), int(pad_width * 0.18))
    pad_x0 = (length - pad_length) // 2
    pad_y0 = (width - pad_width) // 2
    pad_region = np.zeros((width, length), np.uint8)
    pad_region[pad_y0 : pad_y0 + pad_width, pad_x0 : pad_x0 + pad_length] = pad_mask

    sprite[pad_region > 0, 0] = config.pad_color[2]
    sprite[pad_region > 0, 1] = config.pad_color[1]
    sprite[pad_region > 0, 2] = config.pad_color[0]
    sprite[pad_region > 0, 3] = 1.0

    # Woven pad texture: a diagonal lattice plus grain, so the pad does not read
    # as a flat sticker once it is lit by the arm. A real pad is a woven fabric
    # and the weave is the thing that says "fabric" at a glance.
    step = max(3, scale * 4)
    yy, xx = np.mgrid[0:width, 0:length].astype(np.float32)
    period = max(3.0, 2.6 * scale)
    # Below about two output pixels of thread pitch the weave aliases into moire
    # bands as the sprite is foreshortened, which is worse than no weave at all.
    if period / scale >= 2.0:
        lattice = np.sin((xx + yy) * 2.0 * np.pi / period) * np.sin(
            (xx - yy) * 2.0 * np.pi / period
        )
        weave_gain = 1.0 + 0.075 * lattice
        sprite[..., :3] *= np.where(pad_region > 0, weave_gain, 1.0)[..., None]
    pad_noise = np.random.default_rng(1).normal(0.0, 0.02, size=(width, length, 1)).astype(
        np.float32
    )
    sprite[..., :3] = np.clip(
        sprite[..., :3] + pad_noise * (pad_region > 0)[..., None], 0.0, 1.0
    )

    # The pad sits proud of the strip: a darker rim and a light top edge.
    pad_edge = cv2.morphologyEx(pad_region, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    sprite[pad_edge > 0, 0] = config.border_color[2]
    sprite[pad_edge > 0, 1] = config.border_color[1]
    sprite[pad_edge > 0, 2] = config.border_color[0]
    top_band = np.zeros_like(pad_region)
    top_band[pad_y0 : pad_y0 + max(1, scale), pad_x0 : pad_x0 + pad_length] = 255
    top_band = cv2.bitwise_and(top_band, pad_region)
    sprite[top_band > 0, :3] = np.clip(sprite[top_band > 0, :3] * 1.06, 0.0, 1.0)

    # A thin contact shadow along the pad's border, so the pad reads as sitting on
    # the strip rather than being printed on it.
    pad_outside = cv2.dilate(pad_region, np.ones((max(3, scale * 2),) * 2, np.uint8))
    pad_lip = cv2.subtract(pad_outside, pad_region)
    pad_lip = cv2.GaussianBlur(pad_lip.astype(np.float32), (0, 0), max(1.0, scale * 0.8))
    sprite[..., :3] *= (1.0 - 0.07 * (pad_lip / 255.0))[..., None]

    # The pad sits in a shallow well: a soft darkening just inside its lower edge.
    pad_inner = cv2.erode(pad_region, np.ones((max(3, scale * 3),) * 2, np.uint8))
    pad_well = cv2.subtract(pad_region, pad_inner)
    pad_well = cv2.GaussianBlur(pad_well.astype(np.float32), (0, 0), max(1.0, scale))
    sprite[..., :3] *= (1.0 - 0.05 * (pad_well / 255.0))[..., None]

    # Perforations in the adhesive wings: small, sparse, and only where the
    # adhesive is, so they read as holes in a film rather than a woven texture.
    dot = max(2, scale)
    spacing = int(step * 2.5)
    for x in range(scale * 6, length, spacing):
        if pad_x0 - spacing <= x <= pad_x0 + pad_length + spacing:
            continue
        for y in range(scale * 6, width - scale * 6, spacing):
            if body[y, x] == 0:
                continue
            sprite[y : y + dot, x : x + dot, :3] *= 0.78

    # A non-repeating break-up over the whole strip, so the adhesive is not one
    # flat field of colour at 1:1. A small noise grid upsampled smoothly is
    # cheaper than a texture and has no visible repeat.
    break_up = cv2.resize(
        np.random.default_rng(4).normal(0.0, 1.0, (18, 50)).astype(np.float32),
        (length, width),
        interpolation=cv2.INTER_CUBIC,
    )
    sprite[..., :3] *= np.clip(1.0 + 0.012 * break_up[..., None], 0.94, 1.06)

    grain = np.random.default_rng(0).normal(0.0, 0.015, size=(width, length, 1)).astype(np.float32)
    sprite[..., :3] = np.clip(sprite[..., :3] + grain * (sprite[..., 3:4] > 0), 0.0, 1.0)

    reduced = cv2.resize(sprite, (length_px, width_px), interpolation=cv2.INTER_AREA)
    return np.clip(reduced, 0.0, 1.0)
