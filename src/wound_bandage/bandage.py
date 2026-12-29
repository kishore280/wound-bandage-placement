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


def _gauze_field(
    shape: tuple[int, int],
    pitch_px: float,
    duty: float,
    seed: int = 21,
) -> tuple[np.ndarray, np.ndarray]:
    """An open-weave gauze: two thread systems, plain weave, holes between them.

    A plain weave is the crossing of a warp thread and a weft thread, one over the
    other, with a square aperture wherever neither covers the surface. That is why
    gauze reads as gauze and a smooth weave does not: the pad has holes in it, and
    the holes are dark because they look into the pad rather than at it.

    Threads wander and vary in width, because a printed grid is exactly what a
    drawn pad looks like when it is wrong. Returns the height field in [0, 1] and
    the aperture mask in [0, 1].
    """
    height, width = shape
    pitch = max(2.0, float(pitch_px))
    rng = np.random.default_rng(seed)

    # A smooth distortion field bends the whole grid, the way cloth does when it
    # is pulled onto a limb; without it the mesh is a printed pattern.
    coarse = max(4, int(max(height, width) / max(4.0, pitch * 2.0)))
    distortion = rng.normal(0.0, 1.0, (coarse, coarse)).astype(np.float32)
    distortion = cv2.GaussianBlur(distortion, (0, 0), 1.2)
    distortion = cv2.resize(distortion, (width, height), interpolation=cv2.INTER_CUBIC)
    distortion /= max(1e-6, float(distortion.std()))

    ys, xs = np.mgrid[0:height, 0:width].astype(np.float32)
    u = (xs + 0.16 * pitch * distortion) / pitch
    v = (ys + 0.16 * pitch * np.roll(distortion, 1, axis=0)) / pitch

    iu = np.floor(u).astype(np.int32)
    iv = np.floor(v).astype(np.int32)
    fu = u - iu
    fv = v - iv

    # Per-thread width, so no two threads are the same thickness.
    widths = 1.0 + 0.14 * np.random.default_rng(seed + 1).normal(0.0, 1.0, 4096).astype(np.float32)
    duty_u = np.clip(duty * widths[iu % 4096], 0.30, 0.86)
    duty_v = np.clip(duty * widths[iv % 4096], 0.30, 0.86)

    def thread_profile(f: np.ndarray, cover: np.ndarray) -> np.ndarray:
        """A rounded thread cross-section: zero outside its own width."""
        phase = np.clip(f / np.maximum(cover, 1e-3), 0.0, 1.0)
        # ^0.65 fattens the thread where it meets its neighbours, which is what
        # rounds a gauze hole off at the corners instead of leaving a square gap.
        profile = np.sin(np.pi * phase) ** 0.65
        return np.where(f < cover, profile, 0.0)

    warp = thread_profile(fu, duty_u)
    weft = thread_profile(fv, duty_v)

    # Plain weave: alternate which thread rides on top, cell by cell.
    on_top = ((iu + iv) % 2) == 0
    warp_h = np.where(on_top, warp, 0.55 * warp)
    weft_h = np.where(on_top, 0.55 * weft, weft)
    height_field = np.maximum(warp_h, weft_h)

    # Slubs and thinning along a thread, at a scale much longer than the pitch.
    along = np.random.default_rng(seed + 2).normal(0.0, 1.0, (1, max(8, int(width / 4))))
    along = cv2.resize(along, (width, 1), interpolation=cv2.INTER_CUBIC)
    along = cv2.GaussianBlur(along, (0, 0), max(1.0, pitch * 0.6))
    along = np.clip(1.0 + 0.18 * along / max(1e-6, float(along.std())), 0.6, 1.4)
    height_field = height_field * along

    aperture = ((warp <= 1e-3) & (weft <= 1e-3)).astype(np.float32)
    aperture = cv2.GaussianBlur(aperture, (0, 0), max(0.45, 0.18 * pitch))
    return height_field.astype(np.float32), np.clip(aperture, 0.0, 1.0)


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
    shade = shade * (1.0 - 0.13 * away * core_soft)
    shade = shade * (1.0 + 0.10 * ridge)
    return shade


from pathlib import Path

_PHOTO_ASSET = Path(__file__).resolve().parent / "assets" / "fabric_bandaid.png"
_PHOTO_CACHE: np.ndarray | None = None


def _load_photo_asset() -> np.ndarray | None:
    """Load the bundled RGBA fabric bandage sprite, cached as float32 [0, 1]."""
    global _PHOTO_CACHE
    if _PHOTO_CACHE is not None:
        return _PHOTO_CACHE
    if not _PHOTO_ASSET.is_file():
        return None
    raw = cv2.imread(str(_PHOTO_ASSET), cv2.IMREAD_UNCHANGED)
    if raw is None or raw.ndim != 3 or raw.shape[2] != 4:
        return None
    _PHOTO_CACHE = raw.astype(np.float32) / 255.0
    return _PHOTO_CACHE


def _render_photo_dressing(length_px: int, width_px: int) -> Dressing | None:
    """Resize and de-bias the real fabric-texture bandage asset.

    Preserves the authentic cotton-twill weave and subtle pressed pad contour
    while compressing the harsh studio side-lighting (pad bevel swings from
    L=38 to L=91) and trimming the cool grey bottom-edge tint.
    """
    asset = _load_photo_asset()
    if asset is None:
        return None
    src_h, src_w = asset.shape[:2]
    # Trim the cool grey bottom-edge rows inherited from the studio shadow.
    trim = max(2, int(round(src_h * 0.025)))
    rgb = asset[..., :3].copy()
    alpha = asset[..., 3].copy()
    # Neutralize studio shading and desaturate the asset's terracotta/peach cast
    # toward muted real-world Band-Aid khaki-beige.
    lab = cv2.cvtColor(np.clip(rgb, 0.0, 1.0), cv2.COLOR_BGR2LAB)
    fg = alpha > 0.7
    if fg.sum() > 64:
        L = lab[..., 0]
        med_L = float(np.median(L[fg]))
        low_L = cv2.GaussianBlur(L, (0, 0), max(4.0, src_h * 0.04))
        hf_L = L - low_L
        low_L_flat = med_L + (low_L - med_L) * 0.28
        lab[..., 0] = np.clip(low_L_flat + hf_L * 0.88 + 5.0, 0.0, 100.0)
        # Shift a* (red-green) down and gently desaturate both a*/b* around 0
        # so the strip reads as muted khaki-beige rather than salmon/orange.
        a_ch = lab[..., 1]
        b_ch = lab[..., 2]
        med_b = float(np.median(b_ch[fg]))
        low_b = b_ch < (med_b - 5.0)
        b_ch = np.where(fg & low_b, 0.35 * b_ch + 0.65 * med_b, b_ch)
        lab[..., 1] = np.where(fg, (a_ch - 6.8) * 0.65, a_ch)
        lab[..., 2] = np.where(fg, b_ch * 0.86, b_ch)
        rgb = np.clip(cv2.cvtColor(lab, cv2.COLOR_LAB2BGR), 0.0, 1.0)
    rgba = np.dstack([rgb, alpha])
    if src_h > 2 * trim + 8:
        rgba = rgba[: src_h - trim, :, :]
        edge_ramp = np.linspace(1.0, 0.0, 3, dtype=np.float32)[:, None]
        rgba[-3:, :, 3] *= edge_ramp

    # Never squash a 3.8:1 fabric strip into a ~1:1 wrap — that stretches the
    # woven threads fat and smears the pad into a blotch.
    ah, aw = rgba.shape[:2]
    target_aspect = float(length_px) / max(1.0, float(width_px))
    is_wrap = target_aspect < 1.35
    if is_wrap:
        # Trim the smooth antialiased top border and bottom studio shadow rows,
        # and sample from the clean woven left wing so there is no flat peach
        # stripe or embossed pad seam across the finger wrap.
        y0 = int(round(ah * 0.07))
        y1 = int(round(ah * 0.90))
        sub = rgba[y0:y1, :, :]
        sh = sub.shape[0]
        crop_w = max(16, min(int(round(sh * target_aspect)), int(round(aw * 0.24))))
        x0 = max(0, int(round(aw * 0.07)))
        x1 = min(aw, x0 + crop_w)
        rgba_crop = sub[:, x0:x1, :].copy()
        rgba_crop[:, :, 3] = 1.0
        # Keep top/bottom ends softly feathered where the wrap curves behind the limb;
        # keep the left/right edges solid and crisp like real woven side seams.
        rgba_crop[:, :2, 3] = np.linspace(0.0, 1.0, 2, dtype=np.float32)[None, :]
        rgba_crop[:, -2:, 3] = np.linspace(1.0, 0.0, 2, dtype=np.float32)[None, :]
        c_lab = cv2.cvtColor(np.clip(rgba_crop[..., :3], 0.0, 1.0), cv2.COLOR_BGR2LAB)
        c_L = c_lab[..., 0]
        c_med = float(np.median(c_L))
        c_low = cv2.GaussianBlur(c_L, (0, 0), max(5.0, sh * 0.09))
        c_lab[..., 0] = np.clip(c_med + (c_low - c_med) * 0.14 + (c_L - c_low) * 0.92, 0.0, 100.0)
        rgba_crop[..., :3] = np.clip(cv2.cvtColor(c_lab, cv2.COLOR_LAB2BGR), 0.0, 1.0)
        rgba = rgba_crop
    else:
        # On normal elongated bandages, gently lift the raised center gauze pad
        # so it catches overhead light instead of looking recessed/muddy.
        p_lab = cv2.cvtColor(np.clip(rgba[..., :3], 0.0, 1.0), cv2.COLOR_BGR2LAB)
        pad_mask = np.zeros((ah, aw), np.float32)
        pad_mask[int(ah * 0.18) : int(ah * 0.82), int(aw * 0.34) : int(aw * 0.66)] = 1.0
        pad_mask = cv2.GaussianBlur(pad_mask, (0, 0), max(3.0, ah * 0.04))
        p_lab[..., 0] = np.clip(p_lab[..., 0] + 3.0 * pad_mask, 0.0, 100.0)
        rgba[..., :3] = np.clip(cv2.cvtColor(p_lab, cv2.COLOR_LAB2BGR), 0.0, 1.0)

    interp = cv2.INTER_AREA if (length_px < rgba.shape[1] or width_px < rgba.shape[0]) else cv2.INTER_CUBIC
    resized = cv2.resize(rgba, (length_px, width_px), interpolation=interp)

    if is_wrap:
        # Cylindrical wrap shading runs ALONG the strip length (top-to-bottom
        # around the finger circumference), NOT across its flat left/right seams.
        # Bias light upward (+0.35 rad) so the top ridge catches light while the
        # underside drops steeply into shadow matching the real finger.
        u = np.linspace(-1.0, 1.0, length_px, dtype=np.float32)[None, :]
        theta = np.clip(u * 1.25, -1.35, 1.35)
        cos_lit = np.maximum(0.0, np.cos(theta + 0.35))
        form = 0.44 + 0.60 * np.power(cos_lit, 0.80)

        # Subtle raised center gauze-pad cushion: real fabric plasters are
        # noticeably thicker over the wound pad even when wrapped around a digit.
        pad_h = np.zeros((width_px, length_px), np.float32)
        pw = int(round(width_px * 0.56))
        pl = int(round(length_px * 0.48))
        y0p = max(0, (width_px - pw) // 2)
        x0p = max(0, (length_px - pl) // 2)
        r_pad = max(4, int(round(min(pw, pl) * 0.20)))
        pad_u8 = _rounded_rect((pw, pl), r_pad)
        pad_h[y0p : y0p + pw, x0p : x0p + pl] = pad_u8.astype(np.float32) / 255.0
        sig_pad = max(2.5, 0.045 * float(min(width_px, length_px)))
        pad_smooth = cv2.GaussianBlur(pad_h, (0, 0), sig_pad)
        gx_p = cv2.Sobel(pad_smooth, cv2.CV_32F, 1, 0, ksize=3)
        gy_p = cv2.Sobel(pad_smooth, cv2.CV_32F, 0, 1, ksize=3)
        # Overhead-left directional pillow bevel + slight matte crown lift.
        pillow = 1.0 + 0.045 * pad_smooth - 0.16 * gx_p - 0.09 * gy_p
        form = form * np.clip(pillow, 0.88, 1.12)
    else:
        across = np.linspace(-1.0, 1.0, width_px, dtype=np.float32)[:, None]
        form = 1.02 - 0.04 * np.abs(across) ** 1.5

    resized[..., :3] = np.clip(resized[..., :3] * form[..., None], 0.0, 1.0)
    resized[..., 3] = np.clip(resized[..., 3], 0.0, 1.0)
    lift = np.zeros((width_px, length_px), np.float32)
    return Dressing(sprite=resized, lift=lift)


def render_dressing(
    length_px: int,
    width_px: int,
    config: RenderConfig,
    light_direction: tuple[float, float] = (0.72, 0.69),
    pixel_scale: float = 1.0,
) -> Dressing:
    """Draw or load the dressing with its long axis horizontal.

    ``light_direction`` is the image-space direction the light comes from, already
    rotated into the strip's own frame, so the shading, the sheen and the crease
    highlights all agree with the arm's own light.
    """
    length_px = max(12, int(round(length_px)))
    width_px = max(8, int(round(width_px)))
    if getattr(config, "style", "procedural") == "photo":
        photo = _render_photo_dressing(length_px, width_px)
        if photo is not None:
            return photo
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

    # Gentle organic fabric tension across the strip when pressed onto skin.
    # Kept very subtle so it never reads as stamped brackets or scars.
    amplitude = max(0.6, 0.014 * width)
    creases = (
        (0.20, 84.0, 0.34 * width, amplitude, 0.09, 0.19),
        (0.76, 118.0, 0.24 * width, 0.45 * amplitude, 0.08, 0.16),
    )
    height, core = _crease_field(length, width, creases)

    # Subtle edge lift mask (drives a faint occlusion shadow without cutting a notch).
    tip_start = 0.89 * length
    tip = np.clip((columns - tip_start) / max(1.0, length - tip_start), 0.0, 1.0) ** 1.8
    corner = np.clip((rows - width * 0.45) / max(1.0, width * 0.55), 0.0, 1.0) ** 1.5
    lift = (tip[None, :] * corner).astype(np.float32)
    height = height + lift * (0.025 * width)

    unevenness = 1.0 + 0.010 * np.sin(2.0 * np.pi * columns / length * 0.9 + 1.4)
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

    # ---- continuous flexible-fabric backing ---------------------------------
    # A real fabric adhesive bandage has one continuous woven cloth outer layer
    # across the whole strip. The non-stick gauze pad sits underneath, showing
    # only as a slightly brighter, softly raised rounded rectangle contour.
    px_per_mm = width_px / max(1e-6, float(config.strip_width_mm))
    pitch_out = float(config.weave_pitch_mm) * px_per_mm
    pitch = max(2.2 * px, pitch_out * px)
    gauze, aperture = _gauze_field((width, length), pitch, config.weave_duty, seed=21)
    fuzz = _gabor_noise((width, length), max(1.5, pitch * 0.28), 45.0, seed=13, spread=0.5)
    fuzz = fuzz / max(1e-6, float(fuzz.std()))
    fade = float(np.clip((pitch_out - 1.4) / 1.8, 0.0, 1.0))
    gauze = gauze * fade
    aperture = aperture * fade

    fabric_height = gauze + 0.08 * fuzz * (1.0 - aperture)
    fabric_height = cv2.GaussianBlur(fabric_height, (0, 0), max(0.5, 0.35 * px))
    fabric_normals = _normals(fabric_height * (1.6 * px), scale=1.0)
    light_local = np.array(
        [light_direction[0], light_direction[1], 0.68], dtype=np.float32
    )
    light_local /= np.linalg.norm(light_local)
    diffuse = np.clip(
        fabric_normals[..., 0] * light_local[0]
        + fabric_normals[..., 1] * light_local[1]
        + fabric_normals[..., 2] * light_local[2],
        0.0,
        1.0,
    )
    view = np.array([0.0, 0.0, 1.0], np.float32)
    half = light_local + view
    half /= np.linalg.norm(half)
    specular = np.clip(
        fabric_normals[..., 0] * half[0]
        + fabric_normals[..., 1] * half[1]
        + fabric_normals[..., 2] * half[2],
        0.0,
        1.0,
    ) ** 24

    # Subtle continuous weave over the ENTIRE strip (wings + center).
    hole = aperture * config.aperture_darkness
    albedo = (1.0 - hole) * (1.0 + 0.022 * fuzz)
    fabric_shade = (0.95 + 0.07 * diffuse) * albedo + 0.006 * specular * (1.0 - aperture)
    sprite[..., :3] *= fabric_shade[..., None]

    # Hidden gauze pad underneath: gentle raised pillow + slight brightness lift.
    pad_soft = cv2.GaussianBlur(pad_region.astype(np.float32) / 255.0, (0, 0), max(2.0, 2.8 * px))
    pad_color_bgr = np.array(
        [config.pad_color[2], config.pad_color[1], config.pad_color[0]], dtype=np.float32
    )
    pad_lit = pad_color_bgr[None, None, :] * fabric_shade[..., None]
    sprite[..., :3] = sprite[..., :3] * (1.0 - 0.65 * pad_soft[..., None]) + pad_lit * (0.65 * pad_soft[..., None])
    sprite[..., 3] = np.maximum(sprite[..., 3], pad_soft)

    # Soft pressed cushion seam around the hidden gauze pad.
    pad_outside = cv2.dilate(pad_region, np.ones((max(3, int(px * 3)),) * 2, np.uint8))
    pad_lip = cv2.subtract(pad_outside, pad_region)
    pad_lip = cv2.GaussianBlur(pad_lip.astype(np.float32), (0, 0), max(1.6, px * 1.6))
    sprite[..., :3] *= (1.0 - 0.055 * (pad_lip / 255.0))[..., None]
    pad_inner = cv2.erode(pad_region, np.ones((max(3, int(px * 4)),) * 2, np.uint8))
    pad_well = cv2.subtract(pad_region, pad_inner)
    pad_well = cv2.GaussianBlur(pad_well.astype(np.float32), (0, 0), max(1.6, px * 1.5))
    sprite[..., :3] *= (1.0 + 0.025 * (pad_well / 255.0))[..., None]

    # Subtle cylindrical form shading across the strip width.
    across = np.linspace(-1.0, 1.0, width, dtype=np.float32)[:, None]
    form = 1.02 - 0.06 * np.abs(across) ** 1.5
    sprite[..., :3] *= form[..., None]

    # Very subtle matte crown sheen.
    sheen = np.exp(-((across / 0.65) ** 2))
    sprite[..., :3] *= (1.0 + 0.012 * sheen)[..., None]

    # Non-repeating break-up over the whole strip.
    break_up = cv2.resize(
        np.random.default_rng(4).normal(0.0, 1.0, (18, 50)).astype(np.float32),
        (length, width),
        interpolation=cv2.INTER_CUBIC,
    )
    sprite[..., :3] *= np.clip(1.0 + 0.008 * break_up[..., None], 0.96, 1.04)

    # ---- subtle embossed breathable pores on adhesive wings ----------------
    spacing = int(max(6.0, float(config.perforation_spacing_px) * pixel_scale * px))
    radius = max(1, int(round(0.65 * px * max(1.0, pixel_scale))))
    yy, xx = np.mgrid[-radius - 1 : radius + 2, -radius - 1 : radius + 2]
    light_sign = 1.0 if light_local[0] >= 0 else -1.0
    for x in range(spacing, length - spacing, spacing):
        if pad_x0 - spacing // 2 <= x <= pad_x0 + pad_length + spacing // 2:
            continue
        for y in range(spacing, width - spacing, spacing):
            if body[y, x] == 0:
                continue
            rim = (xx**2 + yy**2) <= (radius + 0.7 * px) ** 2
            wall = ((xx - light_sign * 0.4 * px) ** 2 + (yy + 0.3 * px) ** 2) <= (
                radius + 0.3 * px
            ) ** 2
            core_hole = (xx**2 + yy**2) <= (radius - 0.1 * px) ** 2
            ys = slice(y - radius - 1, y + radius + 2)
            xs = slice(x - radius - 1, x + radius + 2)
            patch = sprite[ys, xs, :3]
            patch[rim] *= 0.96
            patch[wall] *= 1.025
            patch[core_hole] *= 0.965
            sprite[ys, xs, :3] = np.clip(patch, 0.0, 1.0)

    # ---- crease shading -----------------------------------------------------
    shade = np.ones((width, length), np.float32)
    height_scale = 0.14 * px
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
        shade = 0.96 + 0.06 * diffuse_h
        shade = shade + 0.012 * specular_h
        depth = np.clip(-height / max(1e-6, np.abs(height).max()), 0.0, 1.0)
        shade = shade * (1.0 - 0.04 * depth)
        shade = cv2.GaussianBlur(shade, (0, 0), max(0.8, 1.2 * px))
        sprite[..., :3] = np.clip(sprite[..., :3] * shade[..., None], 0.0, 1.0)

    fine = cv2.resize(
        np.random.default_rng(9).normal(0.0, 1.0, (max(2, width // 2), max(2, length // 2))).astype(
            np.float32
        ),
        (length, width),
        interpolation=cv2.INTER_LINEAR,
    )
    sprite[..., :3] *= np.clip(1.0 + 0.008 * fine[..., None], 0.96, 1.04)
    grain = (
        np.random.default_rng(0)
        .normal(0.0, 0.005, size=(width, length, 1))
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
