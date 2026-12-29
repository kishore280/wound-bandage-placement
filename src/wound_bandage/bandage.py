"""Rendering the band-aid itself.

The dressing is drawn, not photographed, but it is drawn the way the material
behaves rather than as a flat shape:

* the pad is a woven fabric, so it gets an anisotropic fibre field (Gabor noise,
  the documented fallback when no photographed specimen is available), a height
  field built from that fibre, and relief shading from the height's normals;
* the strip is pressed on by hand, so it carries a cross-wise buckle near one
  end, a shorter diagonal crease in the other wing, and a lifted corner at the
  tip whose cast shadow is added by the compositing shadow pass rather than
  painted in here;
* perforations are geometry: a dark rim, a bright inner wall on the light side
  and a soft core, all drawn at the supersampled scale.

The renderer returns the RGBA sprite and, separately, the lifted-corner mask, so
the shadow pass can throw a real contact shadow under the part that has come off
the skin.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from .config import RenderConfig


@dataclass(frozen=True)
class Dressing:
    """A rendered sprite plus the masks the compositing stage needs."""

    sprite: np.ndarray
    lift: np.ndarray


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


def _gabor_noise(
    shape: tuple[int, int],
    period_px: float,
    angle_deg: float,
    seed: int,
    spread: float = 0.35,
) -> np.ndarray:
    """Anisotropic fibre field: sparse impulses convolved with an oriented Gabor.

    Sparse Gabor convolution (Lagae et al., SIGGRAPH 2009) in its cheap form: a
    random impulse field filtered by a Gabor kernel gives fibres along one
    direction with a controllable pitch, which is exactly what a weave needs.
    Returned normalised to zero mean and unit standard deviation.
    """
    height, width = shape
    rng = np.random.default_rng(seed)
    impulse = (rng.random((height, width)) < 0.02).astype(np.float32)
    impulse *= rng.normal(1.0, 0.4, (height, width)).astype(np.float32)
    sigma = max(1.0, period_px * spread)
    half = int(max(2, math.ceil(3.0 * sigma)))
    theta = math.radians(angle_deg)
    ys, xs = np.mgrid[-half : half + 1, -half : half + 1].astype(np.float32)
    along = xs * math.cos(theta) + ys * math.sin(theta)
    across = -xs * math.sin(theta) + ys * math.cos(theta)
    envelope = np.exp(-(along**2 + across**2) / (2.0 * sigma**2))
    kernel = envelope * np.cos(2.0 * math.pi * across / period_px)
    kernel -= kernel.mean()
    kernel /= max(1e-6, np.abs(kernel).sum())
    field = cv2.filter2D(impulse, -1, kernel, borderType=cv2.BORDER_REFLECT)
    field = cv2.GaussianBlur(field, (0, 0), max(0.5, period_px * 0.25))
    spread_value = float(field.std())
    if spread_value < 1e-6:
        return np.zeros((height, width), np.float32)
    return ((field - field.mean()) / spread_value).astype(np.float32)


def _normals(height: np.ndarray, scale: float) -> np.ndarray:
    """Surface normals from a height field by central differences."""
    dx = (np.roll(height, -1, axis=1) - np.roll(height, 1, axis=1)) * 0.5
    dy = (np.roll(height, -1, axis=0) - np.roll(height, 1, axis=0)) * 0.5
    nx = -scale * dx
    ny = -scale * dy
    nz = np.ones_like(height)
    length = np.sqrt(nx * nx + ny * ny + nz * nz)
    return np.stack([nx / length, ny / length, nz / length], axis=-1)


def _crease_field(
    length: int,
    width: int,
    creases: tuple[tuple[float, float, float, float, float, float], ...],
) -> tuple[np.ndarray, np.ndarray]:
    """Analytic fold field: a step across the fold plus a narrow valley at its root.

    Each crease is ``(x0, angle_deg, half_len, amplitude, width_sharp, width_soft)``.
    The two sides have different widths on purpose: a symmetric crease reads as a
    smudge, not a fold. Returns the height field and the crease-core strength.
    """
    xs = np.arange(length, dtype=np.float32)[None, :]
    ys = np.arange(width, dtype=np.float32)[:, None]
    height = np.zeros((width, length), np.float32)
    core = np.zeros((width, length), np.float32)
    for x0, angle_deg, half_len, amplitude, w_sharp, w_soft in creases:
        theta = math.radians(angle_deg)
        # Distance across the fold and along it, in the sprite's own frame.
        across = -(xs - x0 * length) * math.sin(theta) + (ys - width / 2.0) * math.cos(theta)
        along = (xs - x0 * length) * math.cos(theta) + (ys - width / 2.0) * math.sin(theta)
        # A fold is never a straight line: it bows as it crosses the strip, which
        # is also what stops it reading as a drawn seam.
        across = across + 0.07 * width * (along / max(1e-3, half_len)) ** 2
        taper = np.clip(1.0 - (np.abs(along) / max(1e-3, half_len)) ** 2, 0.0, 1.0)
        # Widths are fractions of the strip's own width, so a fold is the same
        # physical size whatever the strip's pixel size is.
        side = np.where(across > 0, w_sharp, w_soft) * width
        # A fold is a bump on the side the material has risen to, with the valley
        # at its root. Two Gaussians rather than a step: a step has one hard
        # boundary, which reads as a drawn line instead of a fold.
        bump = np.exp(-(((across - 0.9 * side) / (1.05 * side)) ** 2))
        valley = np.exp(-((across / (0.45 * side)) ** 2))
        height += amplitude * taper * (0.55 * bump - 0.9 * valley)
        core = np.maximum(core, taper * valley)
    return height, core


def _crease_pass(
    shade: np.ndarray,
    height: np.ndarray,
    core: np.ndarray,
    light_local: np.ndarray,
    pixel_scale: float,
) -> np.ndarray:
    """Explicit crease shading: dark core, off-centre bright ridge, soft falloff.

    A height field alone gives a soft smudge. The cues that read as a fold are a
    narrow dark core with a highlight displaced toward the light, both tapering
    out at the ends (Mamassian et al. 1998 on cast shadows; the specular-convexity
    work on off-centre highlights).
    """
    ridge_offset = 2.6 * pixel_scale
    direction = np.sign(light_local[0]) if abs(light_local[0]) > 1e-3 else 1.0
    matrix = np.float32([[1, 0, direction * ridge_offset], [0, 1, 0]])
    ridge = cv2.warpAffine(core, matrix, (core.shape[1], core.shape[0]))
    ridge = cv2.GaussianBlur(ridge, (0, 0), max(1.2, 2.4 * pixel_scale))
    core_soft = cv2.GaussianBlur(core, (0, 0), max(1.2, 3.5 * pixel_scale))
    # Occlusion is stronger where the surface turns away from the light.
    away = np.clip(0.55 - 0.45 * light_local[2], 0.15, 1.0)
    shade = shade * (1.0 - 0.08 * away * core_soft)
    shade = shade * (1.0 + 0.07 * ridge)
    return shade


def render_dressing(
    length_px: int,
    width_px: int,
    config: RenderConfig,
    light_direction: tuple[float, float] = (0.72, 0.69),
    pixel_scale: float = 1.0,
) -> Dressing:
    """Draw the dressing with its long axis horizontal.

    ``light_direction`` is the image-space direction the light comes from, already
    rotated into the strip's own frame, so the shading, the sheen and the crease
    highlights all agree with the arm's own light.
    """
    length_px = max(12, int(round(length_px)))
    width_px = max(8, int(round(width_px)))
    scale = max(1, int(config.supersample))
    # A very large placement would make the supersampled buffer enormous; cap it.
    scale = max(1, min(scale, int(2600 / max(length_px, 1))))
    length = length_px * scale
    width = width_px * scale
    px = float(scale)

    sprite = np.zeros((width, length, 4), np.float32)
    body = _rounded_rect((width, length), width // 2)

    columns = np.arange(length, dtype=np.float32)
    rows = np.arange(width, dtype=np.float32)[:, None]

    # A real dressing is pressed on by hand: the outline is not a perfect pill.
    wobble = (
        1.0
        + 0.022 * np.sin(2.0 * np.pi * columns / length * 1.7 + 0.6)
        + 0.012 * np.sin(2.0 * np.pi * columns / length * 3.9 + 2.1)
    )
    half_width = (width / 2.0) * wobble
    inside = np.abs(rows - width / 2.0) <= half_width[None, :]
    body = np.where(inside, body, 0).astype(np.uint8)

    # Creases: a buckle across the strip near one end, a shorter diagonal crease
    # in the opposite wing. Amplitude is in sprite pixels so it scales with size.
    amplitude = max(2.0, 0.042 * width)
    creases = (
        (0.18, 82.0, 0.38 * width, amplitude, 0.055, 0.13),
        (0.74, 124.0, 0.26 * width, 0.5 * amplitude, 0.045, 0.10),
    )
    height, core = _crease_field(length, width, creases)

    # A lifted corner at the far end: the tip curls off the skin. The mask drives
    # the compositing shadow pass, the silhouette notch and the under-lift dark.
    lift = np.zeros((width, length), np.float32)
    tip_start = 0.86 * length
    tip = np.clip((columns - tip_start) / max(1.0, length - tip_start), 0.0, 1.0) ** 1.6
    corner = np.clip((rows - width * 0.35) / max(1.0, width * 0.65), 0.0, 1.0) ** 1.3
    lift = (tip[None, :] * corner).astype(np.float32)
    height = height + lift * (0.08 * width)

    # Silhouette notch: a fold deep enough to shade has to move the outline.
    notch = 1.0 - 0.035 * np.clip(core.max(axis=0) / max(1e-6, core.max()), 0.0, 1.0)
    half_width = half_width * notch
    inside = np.abs(rows - width / 2.0) <= half_width[None, :]
    body = np.where(inside, body, 0).astype(np.uint8)
    # The lifted tip pulls back, so a sliver of skin shows under it.
    body = np.where(lift > 0.86, 0, body).astype(np.uint8)

    unevenness = 1.0 + 0.028 * np.sin(2.0 * np.pi * columns / length * 0.9 + 1.4)
    sprite[..., 0] = config.adhesive_color[2]
    sprite[..., 1] = config.adhesive_color[1]
    sprite[..., 2] = config.adhesive_color[0]
    sprite[..., :3] *= unevenness[None, :, None]
    sprite[..., 3] = (body > 0).astype(np.float32) * config.adhesive_alpha

    pad_length = int(length * config.pad_length_fraction)
    pad_width = int(width * config.pad_width_fraction)
    pad_mask = _rounded_rect((pad_width, pad_length), int(pad_width * 0.18))
    pad_x0 = (length - pad_length) // 2
    pad_y0 = (width - pad_width) // 2
    pad_region = np.zeros((width, length), np.uint8)
    pad_region[pad_y0 : pad_y0 + pad_width, pad_x0 : pad_x0 + pad_length] = pad_mask
    pad_bool = pad_region > 0

    sprite[pad_bool, 0] = config.pad_color[2]
    sprite[pad_bool, 1] = config.pad_color[1]
    sprite[pad_bool, 2] = config.pad_color[0]
    sprite[pad_bool, 3] = 1.0

    # ---- pad material -------------------------------------------------------
    # Weave pitch is set in output pixels and converted to sprite pixels, so the
    # fibre detail is the same size on the arm whatever the strip's size is.
    pitch_out = max(3.0, float(config.weave_pitch_px) * pixel_scale)
    pitch = pitch_out * px
    warp = _gabor_noise((width, length), pitch, 8.0, seed=11)
    weft = _gabor_noise((width, length), pitch, 98.0, seed=12)
    # A second, finer octave: individual fibres inside the threads.
    fuzz = _gabor_noise((width, length), pitch * 0.42, 45.0, seed=13, spread=0.5)
    weave = 0.62 * warp + 0.62 * weft + 0.35 * fuzz
    weave = weave / max(1e-6, float(weave[pad_bool].std()))
    # Fade the weave out where its pitch falls under about two output pixels,
    # where it would alias into moire rather than read as fabric.
    fade = float(np.clip((pitch_out / pixel_scale - 1.4) / 1.6, 0.0, 1.0))
    weave = weave * fade

    pad_height = 0.9 * weave + 0.35 * np.roll(weave, 1, axis=1)
    pad_height = cv2.GaussianBlur(pad_height, (0, 0), max(0.6, 0.7 * px))
    pad_normals = _normals(pad_height * (2.2 * px), scale=1.0)
    light_local = np.array(
        [light_direction[0], light_direction[1], 0.55], dtype=np.float32
    )
    light_local /= np.linalg.norm(light_local)
    diffuse = np.clip(
        pad_normals[..., 0] * light_local[0]
        + pad_normals[..., 1] * light_local[1]
        + pad_normals[..., 2] * light_local[2],
        0.0,
        1.0,
    )
    view = np.array([0.0, 0.0, 1.0], np.float32)
    half = light_local + view
    half /= np.linalg.norm(half)
    specular = np.clip(
        pad_normals[..., 0] * half[0]
        + pad_normals[..., 1] * half[1]
        + pad_normals[..., 2] * half[2],
        0.0,
        1.0,
    ) ** 24
    albedo = 1.0 + 0.040 * weave
    relief = (0.91 + 0.15 * diffuse) * albedo
    pad_shade = relief + 0.06 * specular
    sprite[..., :3] = np.where(
        pad_bool[..., None], sprite[..., :3] * pad_shade[..., None], sprite[..., :3]
    )

    # The pad sits proud of the strip: a darker rim and a light top edge.
    pad_edge = cv2.morphologyEx(pad_region, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    sprite[pad_edge > 0, 0] = config.border_color[2]
    sprite[pad_edge > 0, 1] = config.border_color[1]
    sprite[pad_edge > 0, 2] = config.border_color[0]
    top_band = np.zeros_like(pad_region)
    top_band[pad_y0 : pad_y0 + max(1, int(px)), pad_x0 : pad_x0 + pad_length] = 255
    top_band = cv2.bitwise_and(top_band, pad_region)
    sprite[top_band > 0, :3] = np.clip(sprite[top_band > 0, :3] * 1.06, 0.0, 1.0)

    # A thin contact shadow along the pad's border, and a shallow well inside it.
    pad_outside = cv2.dilate(pad_region, np.ones((max(3, int(px * 2)),) * 2, np.uint8))
    pad_lip = cv2.subtract(pad_outside, pad_region)
    pad_lip = cv2.GaussianBlur(pad_lip.astype(np.float32), (0, 0), max(1.0, px * 0.8))
    sprite[..., :3] *= (1.0 - 0.07 * (pad_lip / 255.0))[..., None]
    pad_inner = cv2.erode(pad_region, np.ones((max(3, int(px * 3)),) * 2, np.uint8))
    pad_well = cv2.subtract(pad_region, pad_inner)
    pad_well = cv2.GaussianBlur(pad_well.astype(np.float32), (0, 0), max(1.0, px))
    sprite[..., :3] *= (1.0 - 0.05 * (pad_well / 255.0))[..., None]

    # ---- strip surface ------------------------------------------------------
    # Across-width form shading, deliberately weak: a strong gradient reads as
    # plastic, and the arm's own light carries the shading in compositing.
    across = np.linspace(-1.0, 1.0, width, dtype=np.float32)[:, None]
    form = 1.02 - 0.07 * np.abs(across) ** 1.6
    sprite[..., :3] *= form[..., None]

    # A sheen along the strip's long axis, following the arm's highlight.
    sheen = np.exp(-((across / 0.55) ** 2))
    sprite[..., :3] *= (1.0 + 0.035 * sheen)[..., None]

    # Non-repeating break-up over the whole strip.
    break_up = cv2.resize(
        np.random.default_rng(4).normal(0.0, 1.0, (18, 50)).astype(np.float32),
        (length, width),
        interpolation=cv2.INTER_CUBIC,
    )
    sprite[..., :3] *= np.clip(1.0 + 0.012 * break_up[..., None], 0.94, 1.06)

    # ---- perforations as geometry ------------------------------------------
    spacing = int(max(6.0, float(config.perforation_spacing_px) * pixel_scale * px))
    radius = max(1, int(round(0.9 * px * max(1.0, pixel_scale))))
    yy, xx = np.mgrid[-radius - 1 : radius + 2, -radius - 1 : radius + 2]
    light_sign = 1.0 if light_local[0] >= 0 else -1.0
    for x in range(spacing, length - spacing, spacing):
        if pad_x0 - spacing <= x <= pad_x0 + pad_length + spacing:
            continue
        for y in range(spacing, width - spacing, spacing):
            if body[y, x] == 0:
                continue
            # Dark rim, bright inner wall on the light side, soft core.
            rim = (xx**2 + yy**2) <= (radius + 0.9 * px) ** 2
            wall = ((xx - light_sign * 0.6 * px) ** 2 + (yy + 0.4 * px) ** 2) <= (
                radius + 0.4 * px
            ) ** 2
            core_hole = (xx**2 + yy**2) <= (radius - 0.2 * px) ** 2
            ys = slice(y - radius - 1, y + radius + 2)
            xs = slice(x - radius - 1, x + radius + 2)
            patch = sprite[ys, xs, :3]
            patch[rim] *= 0.86
            patch[wall] *= 1.14
            patch[core_hole] *= 0.90
            sprite[ys, xs, :3] = np.clip(patch, 0.0, 1.0)

    # ---- crease shading -----------------------------------------------------
    shade = np.ones((width, length), np.float32)
    height_scale = 0.30 * px
    if np.abs(height).max() > 1e-6:
        normals = _normals(height, scale=height_scale)
        diffuse_h = np.clip(
            normals[..., 0] * light_local[0]
            + normals[..., 1] * light_local[1]
            + normals[..., 2] * light_local[2],
            0.0,
            1.0,
        )
        specular_h = np.clip(
            normals[..., 0] * half[0]
            + normals[..., 1] * half[1]
            + normals[..., 2] * half[2],
            0.0,
            1.0,
        ) ** 30
        shade = 0.90 + 0.16 * diffuse_h
        shade = shade + 0.05 * specular_h
        # Occlusion in the fold root, before the explicit crease pass.
        depth = np.clip(-height / max(1e-6, np.abs(height).max()), 0.0, 1.0)
        shade = shade * (1.0 - 0.16 * depth)
        shade = _crease_pass(shade, height, core, light_local, px)
        # The lifted tip catches the light on its raised face and drops into
        # shadow right where it leaves the skin.
        shade = shade * (1.0 + 0.0 * lift)
        under = np.clip(np.roll(lift, int(max(1, 1.2 * px)), axis=1) - lift, 0.0, 1.0)
        shade = shade * (1.0 - 0.35 * under)
        shade = cv2.GaussianBlur(shade, (0, 0), max(0.5, 0.8 * px))
        sprite[..., :3] = np.clip(sprite[..., :3] * shade[..., None], 0.0, 1.0)

    fine = cv2.resize(
        np.random.default_rng(9).normal(0.0, 1.0, (max(2, width // 2), max(2, length // 2))).astype(
            np.float32
        ),
        (length, width),
        interpolation=cv2.INTER_LINEAR,
    )
    sprite[..., :3] *= np.clip(1.0 + 0.020 * fine[..., None], 0.9, 1.1)
    grain = (
        np.random.default_rng(0)
        .normal(0.0, 0.020, size=(width, length, 1))
        .astype(np.float32)
    )
    sprite[..., :3] = np.clip(sprite[..., :3] + grain * (sprite[..., 3:4] > 0), 0.0, 1.0)

    reduced = cv2.resize(sprite, (length_px, width_px), interpolation=cv2.INTER_AREA)
    lift_reduced = cv2.resize(lift, (length_px, width_px), interpolation=cv2.INTER_AREA)
    return Dressing(
        sprite=np.clip(reduced, 0.0, 1.0),
        lift=np.clip(lift_reduced, 0.0, 1.0),
    )


def render_bandage(
    length_px: int,
    width_px: int,
    config: RenderConfig,
    light_direction: tuple[float, float] = (0.72, 0.69),
    pixel_scale: float = 1.0,
) -> np.ndarray:
    """The sprite alone, for callers that do not need the lift mask."""
    return render_dressing(length_px, width_px, config, light_direction, pixel_scale).sprite
