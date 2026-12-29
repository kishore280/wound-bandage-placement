"""Blending the drawn band-aid onto the photograph.

The stages run in a fixed order, and the order is most of the quality: black level,
colour and light match, three shadow passes, grain matched to the plate, then the
feathered edge. A Poisson blend is available and off by default: an opaque fabric
patch has no gradient worth preserving, and a tight Poisson mask ghosts the border.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from .config import BlendConfig
from .errors import BandageError, PlacementOutOfBoundsError
from .geometry import Placement

_EPS = 1e-4


@dataclass(frozen=True)
class BlendResult:
    image: np.ndarray
    alpha: np.ndarray
    footprint: np.ndarray
    warnings: tuple[str, ...]


def _placement_matrix(
    placement: Placement, sprite_shape: tuple[int, int], taper: float
) -> np.ndarray:
    """The homography from sprite pixels to image pixels for one placement."""
    sprite_h, sprite_w = sprite_shape
    source = np.array(
        [[0, 0], [sprite_w, 0], [sprite_w, sprite_h], [0, sprite_h]], dtype=np.float32
    )
    centre = np.array(placement.center, dtype=np.float32)
    taper = float(np.clip(taper, 0.0, 0.45))
    theta = math.radians(placement.angle_deg)
    along = np.array([math.cos(theta), math.sin(theta)], dtype=np.float32)
    across = np.array([-math.sin(theta), math.cos(theta)], dtype=np.float32)
    half_length = placement.length / 2.0
    near = centre + across * (placement.width / 2.0)
    far = centre - across * (placement.width / 2.0) * (1.0 - taper)
    destination = np.array(
        [
            far - along * half_length,
            far + along * half_length,
            near + along * half_length,
            near - along * half_length,
        ],
        dtype=np.float32,
    )
    return cv2.getPerspectiveTransform(source, destination)


def warp_bandage(
    sprite: np.ndarray,
    placement: Placement,
    image_shape: tuple[int, int],
    taper: float,
) -> np.ndarray:
    """Perspective-warp the sprite onto the placement quad, far edge pulled in by ``taper``.

    The taper is what makes the dressing follow a curved limb instead of lying flat.
    A thin-plate spline would bend the edges further and is not worth the dependency.
    """
    matrix = _placement_matrix(placement, sprite.shape[:2], taper)
    height, width = image_shape[:2]
    return cv2.warpPerspective(
        sprite,
        matrix,
        (width, height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0.0, 0.0, 0.0, 0.0),
    )


def warp_mask(
    mask: np.ndarray,
    placement: Placement,
    image_shape: tuple[int, int],
    taper: float,
) -> np.ndarray:
    """Warp a single-channel sprite mask with the same homography as the sprite."""
    matrix = _placement_matrix(placement, mask.shape[:2], taper)
    height, width = image_shape[:2]
    return cv2.warpPerspective(
        mask.astype(np.float32),
        matrix,
        (width, height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0.0,
    )


def warp_bandage_cylinder(
    sprite: np.ndarray,
    placement: Placement,
    image_shape: tuple[int, int],
    limb_radius_px: float,
    wrap_strength: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Wrap the bandage sprite onto a 3D cylinder using ``cv2.remap``.

    Maps image coordinate ``v`` across the strip width onto cylinder arc-length
    ``R * arcsin(v / R)`` so the fabric weave foreshortens naturally toward the
    grazing edges, and returns both the remapped RGBA sprite and a Lambertian
    ``cos(theta)`` shading map.
    """
    height, width = image_shape[:2]
    sprite_h, sprite_w = sprite.shape[:2]
    radius = max(float(limb_radius_px), placement.width * 0.52)

    theta = math.radians(placement.angle_deg)
    along = np.array([math.cos(theta), math.sin(theta)], dtype=np.float32)
    across = np.array([-math.sin(theta), math.cos(theta)], dtype=np.float32)
    cx, cy = float(placement.center[0]), float(placement.center[1])

    # Compute the remap inside a tight bounding box around the placement for speed.
    half_diag = 0.5 * math.hypot(placement.length, placement.width) + 6.0
    x0 = max(0, int(math.floor(cx - half_diag)))
    x1 = min(width, int(math.ceil(cx + half_diag)))
    y0 = max(0, int(math.floor(cy - half_diag)))
    y1 = min(height, int(math.ceil(cy + half_diag)))

    out = np.zeros((height, width, 4), np.float32)
    shade = np.ones((height, width), np.float32)
    if x1 <= x0 or y1 <= y0:
        return out, shade

    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    dx = xx - cx
    dy = yy - cy
    u_img = dx * along[0] + dy * along[1]
    v_img = dx * across[0] + dy * across[1]

    # Inverse cylinder projection along the across-limb axis.
    sin_t = np.clip(v_img / radius, -0.995, 0.995)
    cos_t = np.sqrt(np.maximum(0.0, 1.0 - sin_t * sin_t))
    v_arc = radius * np.arcsin(sin_t)
    v_mapped = (1.0 - wrap_strength) * v_img + wrap_strength * v_arc

    # Map back to sprite pixel coordinates.
    sx = (u_img / max(placement.length, 1e-4) + 0.5) * sprite_w
    sy = (v_mapped / max(placement.width, 1e-4) + 0.5) * sprite_h

    remapped = cv2.remap(
        sprite,
        sx,
        sy,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0.0, 0.0, 0.0, 0.0),
    )
    # Softly zero pixels beyond the cylinder silhouette edge (|v_img| > radius).
    sil = np.clip((radius - np.abs(v_img)) / 2.0, 0.0, 1.0)
    remapped[..., 3] *= sil

    # Grazing-angle shading (Lambertian cylinder falloff).
    cyl_shade = 0.62 + 0.38 * np.power(cos_t, 0.65)
    cyl_shade = (1.0 - wrap_strength) + wrap_strength * cyl_shade

    out[y0:y1, x0:x1] = remapped
    shade[y0:y1, x0:x1] = cyl_shade
    return out, shade


def estimate_light_direction(
    plate: np.ndarray, exclude: np.ndarray | None = None
) -> tuple[float, float, float]:
    """The light direction from a plane fitted to the plate's low-frequency luminance.

    The third value is the vertical component: a limb is not flat, and an in-plane
    light alone makes the sprite read as a sticker on a table.
    """
    lightness = _luminance(plate)
    height, width = lightness.shape
    sigma = max(4.0, 0.08 * float(min(height, width)))
    smooth = cv2.GaussianBlur(lightness, (0, 0), sigma)
    gx = cv2.Sobel(smooth, cv2.CV_32F, 1, 0, ksize=3) / 8.0
    gy = cv2.Sobel(smooth, cv2.CV_32F, 0, 1, ksize=3) / 8.0
    region = np.ones((height, width), bool)
    if exclude is not None:
        region &= ~(cv2.dilate((exclude > 0).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0)
    if region.sum() < 64:
        return (0.72, 0.69, 0.55)
    dx = float(np.median(gx[region]))
    dy = float(np.median(gy[region]))
    norm = math.hypot(dx, dy)
    if norm < 1e-6:
        return (0.72, 0.69, 0.55)
    # The gradient points toward the bright side, which is where the light is.
    return (dx / norm, dy / norm, 0.55)


def light_in_sprite_frame(
    light: tuple[float, float, float], placement: Placement
) -> tuple[float, float]:
    """Rotate an image-space light direction into the sprite's own axes."""
    theta = math.radians(placement.angle_deg)
    along = np.array([math.cos(theta), math.sin(theta)], dtype=np.float32)
    across = np.array([-math.sin(theta), math.cos(theta)], dtype=np.float32)
    direction = np.array([light[0], light[1]], dtype=np.float32)
    return (float(direction @ along), float(direction @ across))



def feathered_alpha(footprint: np.ndarray, config: BlendConfig) -> np.ndarray:
    """Alpha that is solid inside the footprint and fades out over a few pixels."""
    binary = (footprint > 0).astype(np.float32)
    kernel_size = max(1, int(config.feather_erode_px))
    core = (
        cv2.erode(binary, np.ones((kernel_size, kernel_size), np.uint8))
        if kernel_size > 1
        else binary
    )
    sigma = max(0.1, float(config.feather_blur_sigma))
    return np.clip(cv2.GaussianBlur(core, (0, 0), sigma), 0.0, 1.0)


def ring_mask(footprint: np.ndarray, width: int, exclude: np.ndarray | None) -> np.ndarray:
    kernel = np.ones((2 * width + 1, 2 * width + 1), np.uint8)
    ring = (cv2.dilate(footprint, kernel) > 0) & ~(footprint > 0)
    if exclude is not None:
        ring &= ~(exclude > 0)
    return ring


def _luminance(bgr: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(np.clip(bgr, 0.0, 1.0), cv2.COLOR_BGR2LAB)[..., 0] / 100.0


def match_black_level(
    patch: np.ndarray, plate: np.ndarray, footprint: np.ndarray, ring: np.ndarray
) -> np.ndarray:
    """Lift or crush the patch's black point to the plate's.

    Skipping this is why a synthetic object reads as pasted: its blacks are clean
    where the photograph's blacks are lifted by haze or the sensor floor.
    """
    plate_values = _luminance(plate)[ring]
    patch_values = _luminance(patch)[footprint > 0]
    if plate_values.size == 0 or patch_values.size == 0:
        return patch
    plate_black = float(np.percentile(plate_values, 1.0))
    patch_black = float(np.percentile(patch_values, 1.0))
    offset = plate_black - patch_black
    if abs(offset) < 1e-3:
        return patch
    return np.clip(patch + offset * (1.0 - patch), 0.0, 1.0)


def match_chroma(
    patch: np.ndarray,
    plate: np.ndarray,
    footprint: np.ndarray,
    ring: np.ndarray,
    config: BlendConfig,
) -> np.ndarray:
    """Intrinsic-inspired illuminant tint transfer on ``a*`` and ``b*``.

    Rather than pulling the bandage's albedo fully onto skin redness (which
    turns a tan fabric plaster salmon/pink), we shift only modestly toward the
    surrounding skin's chroma balance so the material keeps its true khaki hue
    while still adapting to warm indoor vs. cool daylight.
    """
    if not config.match_chroma:
        return patch
    patch_lab = cv2.cvtColor(np.clip(patch, 0.0, 1.0), cv2.COLOR_BGR2LAB)
    plate_lab = cv2.cvtColor(np.clip(plate, 0.0, 1.0), cv2.COLOR_BGR2LAB)
    inside = footprint > 0
    if inside.sum() < 8 or ring.sum() < 8:
        return patch
    strength = float(np.clip(config.chroma_strength, 0.0, 1.0))
    for channel in (1, 2):
        patch_values = patch_lab[..., channel][inside]
        ring_values = plate_lab[..., channel][ring]
        patch_mean = float(patch_values.mean())
        ring_mean = float(ring_values.mean())
        # Keep the material's own a* (red-green) mostly intact; let ambient
        # illuminant tint shift b* (blue-yellow) slightly more strongly.
        ch_strength = strength * (0.45 if channel == 1 else 0.85)
        target_mean = patch_mean + ch_strength * (ring_mean - patch_mean)
        # Mild spread adaptation only, avoiding flat desaturated or oversaturated cloth.
        patch_std = float(patch_values.std())
        ring_std = float(ring_values.std())
        scale = float(np.clip(ring_std / patch_std, 0.88, 1.08)) if patch_std > _EPS else 1.0
        scale = 1.0 + ch_strength * (scale - 1.0)
        shifted = (patch_lab[..., channel] - patch_mean) * scale + target_mean
        patch_lab[..., channel] = shifted
    return np.clip(cv2.cvtColor(patch_lab, cv2.COLOR_LAB2BGR), 0.0, 1.0)


def match_luminance(
    patch: np.ndarray,
    plate: np.ndarray,
    footprint: np.ndarray,
    config: BlendConfig,
    ring: np.ndarray | None = None,
) -> np.ndarray:
    """Multiply the patch by the limb's relative low-frequency light.

    Uses the surrounding skin ring as the lighting reference (normalized
    convolution) so a bright towel or dark background behind a finger never
    bleeds into the bandage's shading.
    """
    patch_lab = cv2.cvtColor(np.clip(patch, 0.0, 1.0), cv2.COLOR_BGR2LAB)
    plate_lab = cv2.cvtColor(np.clip(plate, 0.0, 1.0), cv2.COLOR_BGR2LAB)
    inside = footprint > 0
    if inside.sum() < 8:
        return patch
    area = float(inside.sum())
    sigma = max(4.0, 0.14 * float(np.sqrt(area)))
    plate_L = plate_lab[..., 0]
    if ring is not None and int(ring.sum()) >= 32:
        # Sample ONLY the surrounding healthy skin ring — never `inside`, which
        # holds the dark bloody wound that the opaque bandage covers.
        skin_w = ring.astype(np.float32)
        interp_sigma = max(sigma, 0.28 * float(np.sqrt(area)))
        num = cv2.GaussianBlur(plate_L * skin_w, (0, 0), interp_sigma)
        den = cv2.GaussianBlur(skin_w, (0, 0), interp_sigma)
        reference = float(np.median(plate_L[ring]))
        plate_low = np.where(den > 1e-4, num / np.maximum(den, 1e-4), reference)
    else:
        plate_low = cv2.GaussianBlur(plate_L, (0, 0), sigma)
        reference = float(np.median(plate_low[inside]))
    if reference <= _EPS:
        return patch
    ratio = np.clip(plate_low / reference, *config.luminance_clamp)
    # Match the patch's overall brightness gently toward the local skin level so
    # a dark-lit finger does not carry a glowing neon-bright bandage, while
    # keeping a readable tan fabric floor in deep shadow.
    patch_mean = float(np.median(patch_lab[..., 0][inside]))
    if patch_mean > _EPS:
        target_mean = float(np.clip(reference * 1.10, patch_mean * 0.68, patch_mean * 1.20))
        exposure_scale = target_mean / patch_mean
    else:
        exposure_scale = 1.0
    strength = float(np.clip(config.shading_strength, 0.0, 1.0))
    patch_lab[..., 0] = np.clip(
        patch_lab[..., 0] * exposure_scale * np.power(ratio, strength), 0.0, 100.0
    )
    return np.clip(cv2.cvtColor(patch_lab, cv2.COLOR_LAB2BGR), 0.0, 1.0)


def _shadow_colour(plate: np.ndarray, ring: np.ndarray) -> np.ndarray:
    """The plate's own shadow colour: the mean of its darkest ring pixels."""
    values = _luminance(plate)
    if ring.sum() < 16:
        return np.array([0.12, 0.12, 0.13], np.float32)
    threshold = float(np.percentile(values[ring], 5.0))
    darkest = ring & (values <= threshold)
    if darkest.sum() < 8:
        darkest = ring
    # The plate's darkest skin pixel is still lit skin, so darken it moderately
    # so the occlusion reads as soft skin shadow rather than black ink.
    return np.clip(plate[darkest].reshape(-1, 3).mean(axis=0) * 0.62, 0.02, 0.45)


def build_shadow(
    plate: np.ndarray,
    footprint: np.ndarray,
    placement: Placement,
    config: BlendConfig,
    lift: np.ndarray | None = None,
    light: tuple[float, float, float] | None = None,
) -> np.ndarray:
    """Contact, cast, ambient, and under the lifted corner, which is ``lift``.

    The lifted-corner shadow is the cue that says pressed on rather than printed
    (Mamassian et al. 1998), and it belongs in the light pass so it falls in the
    same direction as everything else.
    """
    height, width = plate.shape[:2]
    offset = max(1.0, config.cast_offset * placement.length)
    # Shadow falls opposite the light direction.
    if light is not None:
        lx, ly = float(light[0]), float(light[1])
        lnorm = math.hypot(lx, ly)
        if lnorm > 1e-4:
            direction = np.array([-lx / lnorm, -ly / lnorm], dtype=np.float32)
        else:
            direction = np.array([0.72, 0.69], dtype=np.float32)
    else:
        direction = np.array([0.72, 0.69], dtype=np.float32)

    binary = (footprint > 0).astype(np.float32)

    def shifted_and_blurred(dx: float, dy: float, sigma: float) -> np.ndarray:
        matrix = np.float32([[1, 0, dx], [0, 1, dy]])
        moved = cv2.warpAffine(binary, matrix, (width, height))
        return cv2.GaussianBlur(moved, (0, 0), max(0.4, sigma))

    contact = shifted_and_blurred(direction[0] * 2.0, direction[1] * 2.0, 2.0)
    # Crisp hairline occlusion right where the 0.3mm cloth edge meets the skin.
    hairline = shifted_and_blurred(direction[0] * 1.4, direction[1] * 1.4, 0.9)
    cast = shifted_and_blurred(
        direction[0] * offset, direction[1] * offset, 0.06 * placement.length
    )
    ambient = cv2.GaussianBlur(binary, (0, 0), max(2.0, 0.16 * placement.length))

    # The cast shadow fades with distance from the dressing instead of stopping.
    distance = cv2.distanceTransform((footprint == 0).astype(np.uint8), cv2.DIST_L2, 5)
    fade = np.clip(1.0 - distance / max(1.0, 2.4 * offset), 0.0, 1.0)
    cast = cast * fade

    hairline_opacity = min(0.42, config.contact_opacity * 1.65)
    combined = 1.0 - (
        (1.0 - hairline_opacity * hairline)
        * (1.0 - config.contact_opacity * contact)
        * (1.0 - config.cast_opacity * cast)
        * (1.0 - config.ambient_opacity * ambient)
    )

    if lift is not None and float(lift.max()) > 1e-3 and config.lift_opacity > 0:
        # Tight and dark, only a few pixels from the lifted edge, then it fades.
        lifted = np.clip(lift, 0.0, 1.0)
        shift = max(1.0, 0.012 * placement.length)
        matrix = np.float32([[1, 0, direction[0] * shift], [0, 1, direction[1] * shift]])
        below = cv2.warpAffine(lifted, matrix, (width, height))
        below = cv2.GaussianBlur(below, (0, 0), max(0.8, 0.01 * placement.length))
        # Only outside the dressing: the shadow falls on the skin.
        below = below * (1.0 - np.clip(footprint / 255.0, 0.0, 1.0))
        below = below * np.clip(1.0 - distance / max(1.0, 0.9 * shift + 6.0), 0.0, 1.0)
        combined = 1.0 - (1.0 - combined) * (1.0 - config.lift_opacity * below)

    return np.clip(combined, 0.0, 1.0)


def _grain_source(plate: np.ndarray, ring: np.ndarray, size: int) -> np.ndarray | None:
    """A grain tile lifted from the flattest patch of skin in the plate.

    Real grain is not white noise: it carries demosaic and in-camera sharpening
    correlation, and that correlation is what makes two images read as the same
    camera. High-passing a flat patch of the arm and reusing the result, the way
    AV1's film-grain synthesis does with its template, keeps it.
    """
    values = _luminance(plate)
    residual = values - cv2.GaussianBlur(values, (0, 0), 1.5)
    energy = cv2.blur(residual * residual, (size, size))
    ring_u8 = (ring > 0).astype(np.uint8)
    # Only positions where the whole tile sits inside the ring.
    valid = cv2.erode(ring_u8, np.ones((size, size), np.uint8)) > 0
    if valid.sum() < 16:
        return None
    score = np.where(valid, energy, np.inf)
    cy, cx = np.unravel_index(int(np.argmin(score)), score.shape)
    y0 = int(np.clip(cy - size // 2, 0, max(0, residual.shape[0] - size)))
    x0 = int(np.clip(cx - size // 2, 0, max(0, residual.shape[1] - size)))
    tile = residual[y0 : y0 + size, x0 : x0 + size].astype(np.float32)
    spread = float(tile.std())
    if spread < 1e-5:
        return None
    return (tile - tile.mean()) / spread


def _grain_amplitude(values: np.ndarray, residual: np.ndarray, ring: np.ndarray) -> tuple[float, float]:
    """Fit grain amplitude against luminance from the ring, in three bands.

    Sensor noise is Poissonian plus a read floor, so after the tone curve the
    grain amplitude is a smooth function of output luminance rather than a
    constant. Two or three bands are enough to fit a line.
    """
    lit = values[ring]
    noise = residual[ring]
    if lit.size < 64:
        return (0.0, 0.0)
    edges = np.percentile(lit, [33.3, 66.7])
    bands = [lit <= edges[0], (lit > edges[0]) & (lit <= edges[1]), lit > edges[1]]
    xs: list[float] = []
    ys: list[float] = []
    for band in bands:
        if int(band.sum()) < 16:
            continue
        xs.append(float(lit[band].mean()))
        ys.append(float(noise[band].std()))
    if len(xs) < 2:
        return (float(noise.std()), 0.0)
    slope, intercept = np.polyfit(np.array(xs), np.array(ys), 1)
    return (float(max(0.0, intercept)), float(max(0.0, slope)))


def _tile_noise(shape: tuple[int, int], tile: np.ndarray, seed: int) -> np.ndarray:
    """Cover ``shape`` with random offsets of ``tile``, so no repeat is visible."""
    height, width = shape
    th, tw = tile.shape
    out = np.zeros(shape, np.float32)
    rng = np.random.default_rng(seed)
    for y in range(0, height, th):
        for x in range(0, width, tw):
            dy = int(rng.integers(0, th))
            dx = int(rng.integers(0, tw))
            block = np.roll(np.roll(tile, -dy, axis=0), -dx, axis=1)
            h = min(th, height - y)
            w = min(tw, width - x)
            out[y : y + h, x : x + w] = block[:h, :w]
    return out


def add_grain(
    patch: np.ndarray,
    plate: np.ndarray,
    footprint: np.ndarray,
    ring: np.ndarray,
    seed: int = 0,
    tile_px: int = 64,
) -> np.ndarray:
    """Add grain at the plate's own level and correlation, shaped by luminance."""
    if ring.sum() < 32:
        return patch
    values = _luminance(plate)
    residual = values - cv2.GaussianBlur(values, (0, 0), 1.5)
    sigma = float(residual[ring].std())
    if sigma <= 1e-4:
        return patch
    local = cv2.cvtColor(np.clip(patch, 0.0, 1.0), cv2.COLOR_BGR2LAB)[..., 0] / 100.0
    tile = _grain_source(plate, ring, max(16, int(tile_px)))
    if tile is None:
        noise = np.random.default_rng(seed).normal(0.0, 1.0, patch.shape[:2]).astype(np.float32)
        amplitude = sigma * (0.5 + local)
        return np.clip(
            patch + (noise * amplitude)[..., None] * (footprint > 0)[..., None], 0.0, 1.0
        )
    noise = _tile_noise(patch.shape[:2], tile, seed)
    intercept, slope = _grain_amplitude(values, residual, ring)
    amplitude = np.clip(intercept + slope * local, 0.15 * sigma, 2.5 * sigma)
    return np.clip(
        patch + (noise * amplitude)[..., None] * (footprint > 0)[..., None], 0.0, 1.0
    )


def edge_extend(patch: np.ndarray, footprint: np.ndarray, radius: int = 6) -> np.ndarray:
    """Grow the patch's colour into its own rim.

    A feathered edge that mixes patch colour with arm colour carries the arm into
    the semi-transparent band, which shows up as a bright halo. Filling the band
    with the nearest patch colour first removes that halo.
    """
    known = (footprint > 0).astype(np.float32)
    if known.sum() == 0:
        return patch
    colour = patch * known[..., None]
    for _ in range(max(0, radius)):
        blurred_colour = cv2.blur(colour, (3, 3))
        blurred_weight = cv2.blur(known, (3, 3))
        fillable = (known == 0) & (blurred_weight > 0.02)
        if not fillable.any():
            break
        colour[fillable] = blurred_colour[fillable] / blurred_weight[fillable][..., None]
        known[fillable] = 1.0
    return colour


def _touches_border(footprint: np.ndarray) -> bool:
    return bool(
        footprint[0, :].any()
        or footprint[-1, :].any()
        or footprint[:, 0].any()
        or footprint[:, -1].any()
    )


def composite(
    image: np.ndarray,
    sprite: np.ndarray,
    placement: Placement,
    config: BlendConfig,
    wound_mask: np.ndarray | None = None,
    lift: np.ndarray | None = None,
    light: tuple[float, float, float] | None = None,
    limb_mask: np.ndarray | None = None,
    depth: np.ndarray | None = None,
) -> BlendResult:
    """Warp, match and blend the sprite onto ``image``; returns a new image.

    When ``depth`` (a ``[0, 1]`` monocular depth map from Depth Anything V2) is
    supplied, it drives Lambertian 3D surface shading, gentle normal-based
    perspective wrap, and clean foreground-edge clipping without relying on
    colour thresholds.
    """
    plate = image.astype(np.float32) / 255.0
    cyl_shade: np.ndarray | None = None
    # Use the perspective warp directly when Depth Anything V2 supplies real 3D
    # geometry; fall back to the cylinder heuristic only when depth is absent.
    use_cylinder = False
    limb_radius = 0.0
    if depth is None and limb_mask is not None and limb_mask.any():
        skin_frac = float((limb_mask > 0).mean())
        if 0.05 < skin_frac < 0.92:
            theta = math.radians(placement.angle_deg)
            ax, ay = -math.sin(theta), math.cos(theta)
            cx, cy = placement.center
            h_img, w_img = image.shape[:2]
            max_r = int(0.5 * max(h_img, w_img))
            pos = 0
            neg = 0
            for d in range(1, max_r):
                px = int(round(cx + ax * d))
                py = int(round(cy + ay * d))
                if not (0 <= px < w_img and 0 <= py < h_img):
                    break
                if limb_mask[py, px] > 0 or (wound_mask is not None and wound_mask[py, px] > 0):
                    pos = d
                else:
                    break
            for d in range(1, max_r):
                px = int(round(cx - ax * d))
                py = int(round(cy - ay * d))
                if not (0 <= px < w_img and 0 <= py < h_img):
                    break
                if limb_mask[py, px] > 0 or (wound_mask is not None and wound_mask[py, px] > 0):
                    neg = d
                else:
                    break
            if pos >= 8 and neg >= 8:
                limb_radius = 0.5 * (pos + neg)
                if limb_radius <= placement.width * 3.5:
                    use_cylinder = True
    if use_cylinder:
        warped, cyl_shade = warp_bandage_cylinder(
            sprite, placement, image.shape, limb_radius_px=limb_radius, wrap_strength=0.85
        )
    else:
        warped = warp_bandage(sprite, placement, image.shape, taper=0.08)

    # Gentle depth-guided surface displacement when a real depth map is present.
    # Keep displacement very small on narrow wraps so side seams stay parallel.
    is_wrap = (float(placement.length) / max(1.0, float(placement.width))) < 1.35
    if depth is not None:
        from .depth import depth_to_normals

        normals = depth_to_normals(
            depth,
            smooth_sigma=6.0 if is_wrap else 14.0,
            strength=14.0 if is_wrap else 16.0,
        )
        disp = float((0.004 if is_wrap else 0.042) * placement.width)
        h_img, w_img = image.shape[:2]
        yy, xx = np.mgrid[0:h_img, 0:w_img].astype(np.float32)
        map_x = xx - normals[..., 0] * disp
        map_y = yy - normals[..., 1] * disp
        if is_wrap:
            # Bow the wrap edges slightly outward across the midline so the
            # seams curve around a cylinder instead of reading as straight lines.
            ang = math.radians(placement.angle_deg)
            ux, uy = math.cos(ang), math.sin(ang)
            vx, vy = -math.sin(ang), math.cos(ang)
            cx, cy = placement.center
            u_rel = ((xx - cx) * ux + (yy - cy) * uy) / max(1.0, 0.5 * placement.length)
            v_rel = ((xx - cx) * vx + (yy - cy) * vy) / max(1.0, 0.5 * placement.width)
            arch = 0.055 * (1.0 - np.clip(u_rel, -1.2, 1.2) ** 2) * v_rel * (0.5 * placement.width)
            map_x = map_x - arch * vx
            map_y = map_y - arch * vy
        warped = cv2.remap(
            warped,
            map_x,
            map_y,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0.0, 0.0, 0.0, 0.0),
        )

    warped_lift = (
        warp_mask(lift, placement, image.shape, taper=0.08) if lift is not None else None
    )
    footprint = (warped[..., 3] > 0.25).astype(np.uint8) * 255
    if footprint.sum() == 0:
        footprint = (warped[..., 3] > 0.02).astype(np.uint8) * 255
    if footprint.sum() == 0:
        raise BandageError("the band-aid warped to nothing; the placement is degenerate")
    if _touches_border(footprint):
        raise PlacementOutOfBoundsError(
            "the band-aid would touch the frame edge, where there is no surrounding "
            "skin to match; move the wound away from the edge or crop wider"
        )

    ring_width = max(4, int(0.12 * placement.length))
    ring = ring_mask(footprint, ring_width, wound_mask)
    fg_mask_clip: np.ndarray | None = None
    near_occ_mask: np.ndarray | None = None
    should_clip = is_wrap
    if depth is not None:
        from .depth import depth_foreground_mask

        fg_raw = depth_foreground_mask(depth, wound_mask, margin=0.14)
        # Keep only foreground (limb/skin) pixels in `ring` so a bright white
        # towel or dark background behind a finger never bleaches luminance,
        # chroma, grain, shadow colour, or DOF estimates.
        fg_bin = fg_raw > 0.5
        fg_ring = ring & fg_bin
        if int(fg_ring.sum()) >= 64:
            ring = fg_ring
        # Clever overhang & occluder checks grounded in depth separation:
        # - On broad limbs (knees, forearms, palms), bg_overhang is 0-12% and
        #   far_drop is <=0.45, so rounded corners stay untouched.
        # - On fingertips over background space (cut_finger 55.5%, finger_cut
        #   far_drop 0.73), trim smoothly so the bandage never floats in air.
        # - On clothing/objects sitting closer to the camera in front of the
        #   skin (w08_skin_scratches near_rise 0.44), tuck the bandage behind them.
        fp_bin = footprint > 0
        bg_overhang = float((fp_bin & (fg_raw < 0.25)).sum()) / max(int(fp_bin.sum()), 1)
        if wound_mask is not None and (wound_mask > 0).any() and fp_bin.any():
            w_med = float(np.median(depth[wound_mask > 0]))
            far_drop = float(w_med - np.percentile(depth[fp_bin], 1))
            near_rise = float(np.percentile(depth[fp_bin], 99) - w_med)
            if near_rise >= 0.36:
                occ = (depth > (w_med + 0.18)).astype(np.float32)
                occ = cv2.morphologyEx(occ, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
                near_occ_mask = np.clip(cv2.GaussianBlur(occ, (0, 0), 1.5), 0.0, 1.0)
        else:
            far_drop = 0.0
        should_clip = is_wrap or (bg_overhang >= 0.22) or (far_drop >= 0.58)
        if should_clip:
            # Depth Anything V2's smooth silhouette ramp sits a few pixels inside
            # the true RGB limb edge. Within a narrow band just outside `fg_bin`,
            # extend the clip mask onto pixels whose colour is closer to the
            # sampled foreground skin than to the far background — general across
            # any skin tone or background colour.
            fg_u8 = fg_bin.astype(np.uint8)
            near_out = cv2.dilate(fg_u8, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))) > 0
            band = near_out & ~fg_bin
            bg_ref_mask = ~near_out
            if int(ring.sum()) >= 64 and int(bg_ref_mask.sum()) >= 64 and band.any():
                plate_lab = cv2.cvtColor(np.clip(plate, 0.0, 1.0), cv2.COLOR_BGR2LAB)
                fg_col = np.median(plate_lab[ring], axis=0)
                bg_col = np.median(plate_lab[bg_ref_mask], axis=0)
                # Weight chroma (a*, b*) more strongly than L* so shadowed skin
                # and bright wounds both stay closer to foreground than neutral bg.
                w_lab = np.array([0.45, 1.0, 1.0], dtype=np.float32)
                d_fg = np.linalg.norm((plate_lab - fg_col) * w_lab, axis=2)
                d_bg = np.linalg.norm((plate_lab - bg_col) * w_lab, axis=2)
                snapped = (fg_bin | (band & (d_fg < d_bg))).astype(np.uint8)
                if wound_mask is not None and wound_mask.any():
                    snapped = snapped | (wound_mask > 0).astype(np.uint8)
                # Smooth away 1-2px hair/shadow spikes and contour dents cleanly
                # so the silhouette is a continuous organic curve on any photo.
                k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
                k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
                snapped = cv2.morphologyEx(snapped, cv2.MORPH_OPEN, k_open)
                snapped = cv2.morphologyEx(snapped, cv2.MORPH_CLOSE, k_close)
                if wound_mask is not None and wound_mask.any():
                    snapped = snapped | (wound_mask > 0).astype(np.uint8)
                smooth_f = cv2.GaussianBlur(snapped.astype(np.float32), (0, 0), 3.5)
                snapped = (smooth_f > 0.5).astype(np.uint8)
                fg_dil = cv2.dilate(snapped, np.ones((3, 3), np.uint8), iterations=1)
            else:
                fg_dil = cv2.dilate(fg_u8, np.ones((3, 3), np.uint8), iterations=3)
        else:
            fg_dil = cv2.dilate(fg_bin.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=3)
        fg_mask_clip = np.clip(cv2.GaussianBlur(fg_dil.astype(np.float32), (0, 0), 1.0), 0.0, 1.0)
    warnings: list[str] = []

    patch = warped[..., :3]
    # Extend from high-alpha core pixels only so anti-aliased warpPerspective
    # edge pixels (darkened by borderValue=0) never form dark dashes along the rim.
    core_mask = (warped[..., 3] > 0.50).astype(np.uint8) * 255
    if core_mask.sum() == 0:
        core_mask = footprint
    patch = edge_extend(patch, core_mask, radius=10)
    # Restore fine fabric weave & micro-pores softened by bilinear cv2.remap().
    sharp_base = cv2.GaussianBlur(patch, (0, 0), 0.9)
    patch = np.clip(cv2.addWeighted(patch, 1.32, sharp_base, -0.32, 0.0), 0.0, 1.0)
    # Per-pixel depth-of-field matching: interpolate the surrounding skin's
    # local sharpness across the bandage so out-of-focus wings blur like the
    # camera's bokeh while sharp areas retain crisp woven fabric texture.
    if config.soften_sigma > 0:
        patch = cv2.GaussianBlur(patch, (0, 0), float(config.soften_sigma))
    if ring.sum() >= 64:
        plate_L = _luminance(plate)
        plate_hf = np.abs(plate_L - cv2.GaussianBlur(plate_L, (0, 0), 1.0))
        dof_sigma = max(8.0, 0.22 * float(placement.width))
        w_ring = ring.astype(np.float32)
        num = cv2.GaussianBlur(plate_hf * w_ring, (0, 0), dof_sigma)
        den = cv2.GaussianBlur(w_ring, (0, 0), dof_sigma)
        local_hf = np.where(den > 1e-4, num / np.maximum(den, 1e-4), float(plate_hf[ring].mean()))
        blur_weight = np.clip((0.022 - local_hf) / 0.015, 0.0, 0.95)
        patch_soft = cv2.GaussianBlur(patch, (0, 0), 2.0)
        patch = patch * (1.0 - blur_weight[..., None]) + patch_soft * blur_weight[..., None]
    if config.match_black_level:
        patch = match_black_level(patch, plate, footprint, ring)
    patch = match_chroma(patch, plate, footprint, ring, config)
    patch = match_luminance(patch, plate, footprint, config, ring=ring)
    if depth is not None:
        from .depth import depth_shading

        d_shade = depth_shading(depth, light=light, smooth_sigma=6.0, normal_strength=14.0, ambient=0.86)
        patch = np.clip(patch * d_shade[..., None], 0.0, 1.0)
    elif cyl_shade is not None:
        patch = np.clip(patch * cyl_shade[..., None], 0.0, 1.0)
    # Multi-scale skin-crease AO conformity on the green channel (where palm
    # and skin folds have highest contrast), masked away from the wound itself.
    inside = footprint > 0
    if inside.sum() >= 32:
        g_ch = plate[..., 1]
        g_low = cv2.GaussianBlur(g_ch, (0, 0), max(8.0, 0.09 * float(placement.width)))
        g_mid = cv2.GaussianBlur(g_ch, (0, 0), 2.0)
        crease_hp = np.clip((g_mid - g_low) / np.maximum(g_low, 0.08), -0.45, 0.25)
        crease_mult = np.clip(1.0 + 0.22 * crease_hp, 0.91, 1.03)
        if wound_mask is not None and wound_mask.any():
            w_dil = cv2.dilate((wound_mask > 0).astype(np.uint8), np.ones((11, 11), np.uint8))
            w_soft = cv2.GaussianBlur(w_dil.astype(np.float32), (0, 0), 4.0)
            crease_mult = crease_mult * (1.0 - w_soft) + w_soft
        patch = np.clip(patch * crease_mult[..., None], 0.0, 1.0)
    # Warm skin bounce light in shadows: pure multiplicative darkening pulls
    # fabric shadows toward flat grey/olive, whereas real skin bounces warm
    # amber-red ambient light into the underside of the bandage.
    if inside.sum() >= 32 and ring.sum() >= 32:
        p_lab = cv2.cvtColor(np.clip(patch, 0.0, 1.0), cv2.COLOR_BGR2LAB)
        pl_lab = cv2.cvtColor(np.clip(plate, 0.0, 1.0), cv2.COLOR_BGR2LAB)
        p_L = p_lab[..., 0]
        p_med = float(np.median(p_L[inside]))
        p_std = float(p_L[inside].std())
        r_std = float((_luminance(plate) * 100.0)[ring].std())
        if p_std > 1.0:
            ratio = float(np.clip((r_std * 1.25) / p_std, 0.58, 1.0))
            p_lab[..., 0] = np.clip(p_med + (p_L - p_med) * ratio, 0.0, 100.0)
        # Subtle warm bounce only in pixels darker than ~85% of patch median.
        sh_w = np.clip((0.85 * p_med - p_lab[..., 0]) / max(8.0, 0.35 * p_med), 0.0, 1.0)
        skin_a = float(np.median(pl_lab[..., 1][ring]))
        skin_b = float(np.median(pl_lab[..., 2][ring]))
        bounce = 0.24 * sh_w
        p_lab[..., 1] = p_lab[..., 1] + bounce * (skin_a - p_lab[..., 1])
        p_lab[..., 2] = p_lab[..., 2] + bounce * (skin_b - p_lab[..., 2])
        patch = np.clip(cv2.cvtColor(p_lab, cv2.COLOR_LAB2BGR), 0.0, 1.0)
    # Grain goes on after every resample, blur and colour operation, because each
    # of those would otherwise smear it into something smoother than the plate.
    if config.add_grain:
        patch = add_grain(patch, plate, footprint, ring, tile_px=config.grain_tile_px)
    patch = edge_extend(patch, core_mask, radius=10)

    alpha = feathered_alpha(footprint, config)

    # Sub-pixel directional edge bevel: brighten the thin 1-2px perimeter ring
    # only where the edge normal faces the estimated scene light direction.
    if light is not None:
        lx, ly = float(light[0]), float(light[1])
        ln = math.hypot(lx, ly)
        if ln > 1e-4:
            lx, ly = lx / ln, ly / ln
        else:
            lx, ly = -0.6, -0.8
    else:
        lx, ly = -0.6, -0.8
    eroded_rim = cv2.erode(footprint, np.ones((3, 3), np.uint8), iterations=1)
    rim = ((footprint > 0) & (eroded_rim == 0)).astype(np.float32)
    if rim.any():
        fp_f = (footprint > 0).astype(np.float32)
        gx = cv2.Sobel(fp_f, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(fp_f, cv2.CV_32F, 0, 1, ksize=3)
        gn = np.sqrt(gx * gx + gy * gy) + 1e-6
        # Outward edge normal points from inside (1) to outside (0) = (-gx, -gy)
        lit_dot = np.clip((-gx / gn) * lx + (-gy / gn) * ly, 0.0, 1.0)
        rim_hi = cv2.GaussianBlur(rim * lit_dot, (0, 0), 0.7)
        patch = np.clip(patch * (1.0 + 0.06 * rim_hi)[..., None], 0.0, 1.0)

    # Only clip to the foreground limb silhouette on narrow-limb wraps (`is_wrap`)
    # or when a large fraction of the bandage would float in background space.
    # Broad limbs (knees, forearms, palms) keep their full rounded bandage corners.
    if should_clip and fg_mask_clip is not None:
        alpha = alpha * fg_mask_clip
        footprint = (alpha > 0.25).astype(np.uint8) * 255
    if near_occ_mask is not None:
        alpha = alpha * (1.0 - near_occ_mask)
        footprint = (alpha > 0.25).astype(np.uint8) * 255
    elif not should_clip and is_wrap and limb_mask is not None and limb_mask.any():
        limb_bin = (limb_mask > 0).astype(np.uint8) * 255
        if wound_mask is not None and wound_mask.any():
            limb_bin = cv2.bitwise_or(limb_bin, (wound_mask > 0).astype(np.uint8) * 255)
        limb_bin = cv2.dilate(limb_bin, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
        on_limb = float((inside & (limb_bin > 0)).sum()) / max(int(inside.sum()), 1)
        if 0.60 <= on_limb < 0.995:
            limb_soft = cv2.GaussianBlur(limb_bin.astype(np.float32) / 255.0, (0, 0), 1.0)
            alpha = alpha * np.clip(limb_soft, 0.0, 1.0)
            footprint = (alpha > 0.25).astype(np.uint8) * 255

    # True light wrap: bleed the actual blurred surrounding skin colour softly
    # 2-4px inward over the bandage rim so bright light wraps around the border.
    # When clipping to a silhouette, gate by fg_mask_clip so bright background doesn't halo.
    if footprint.any() and ring.sum() >= 32:
        wrap_src = cv2.GaussianBlur(plate, (0, 0), 3.5)
        eroded_lw = cv2.erode(footprint, np.ones((7, 7), np.uint8), iterations=1)
        inner_band = ((footprint > 0) & (eroded_lw == 0)).astype(np.float32)
        inner_w = cv2.GaussianBlur(inner_band, (0, 0), 1.6) * (footprint > 0).astype(np.float32)
        if should_clip and fg_mask_clip is not None:
            inner_w = inner_w * fg_mask_clip
        lw_alpha = np.clip(0.14 * inner_w, 0.0, 0.16)[..., None]
        patch = np.clip(patch * (1.0 - lw_alpha) + wrap_src * lw_alpha, 0.0, 1.0)

    # Thin adhesive edge micro-translucency: outermost 1-2px is thinner tape
    # than the padded centre, so let a hint of skin show through the rim.
    if rim.any():
        rim_soft = cv2.GaussianBlur(rim, (0, 0), 0.7)
        alpha = alpha * (1.0 - 0.14 * np.clip(rim_soft * 1.4, 0.0, 1.0))

    # Edge hair peek-through: dark thin hairs near the perimeter cross slightly
    # over the outer edge instead of stopping at a razor-sharp cut (masked away
    # from the wound so scabs/redness never bleed through).
    if footprint.any():
        gray_p = _luminance(plate)
        k_hair = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        hair_resp = cv2.morphologyEx((gray_p * 255.0).astype(np.uint8), cv2.MORPH_BLACKHAT, k_hair).astype(np.float32) / 255.0
        # Keep only strong thin dark ridges inside an ~8px perimeter band.
        eroded_h = cv2.erode(footprint, np.ones((15, 15), np.uint8), iterations=1)
        hair_band = ((footprint > 0) & (eroded_h == 0)).astype(np.float32)
        hair_mask = np.clip((hair_resp - 0.09) / 0.14, 0.0, 1.0) * hair_band
        if wound_mask is not None and wound_mask.any():
            w_guard = cv2.dilate((wound_mask > 0).astype(np.uint8), np.ones((13, 13), np.uint8))
            hair_mask = hair_mask * (1.0 - cv2.GaussianBlur(w_guard.astype(np.float32), (0, 0), 3.0))
        if hair_mask.max() > 0.05:
            hair_soft = np.clip(cv2.GaussianBlur(hair_mask, (0, 0), 0.6), 0.0, 0.65)
            alpha = alpha * (1.0 - 0.55 * hair_soft)

    shadow = build_shadow(plate, footprint, placement, config, lift=warped_lift, light=light)
    if should_clip and fg_mask_clip is not None:
        # Shadows fall on the skin, never onto empty air/background behind a limb.
        shadow = shadow * fg_mask_clip
    if near_occ_mask is not None:
        shadow = shadow * (1.0 - near_occ_mask)
    if is_wrap:
        # Slightly softer contact shadow on narrow wraps so side seams stay clean.
        shadow = shadow * 0.65
    shadow_colour = _shadow_colour(plate, ring)
    base = plate * (1.0 - shadow[..., None]) + shadow_colour * shadow[..., None]

    result = base * (1.0 - alpha[..., None]) + patch * alpha[..., None]

    if config.seamless_clone:
        # Kept for comparison only: the mask is dilated so its boundary sits in
        # arm pixels, which is the only way Poisson does not ghost the border.
        inner = cv2.dilate(footprint, np.ones((9, 9), np.uint8))
        if _touches_border(inner):
            warnings.append("Poisson blend skipped: the mask reached the frame edge")
        else:
            source = (np.clip(base, 0, 1) * 255).astype(np.uint8)
            source[footprint > 0] = (np.clip(patch, 0, 1) * 255).astype(np.uint8)[footprint > 0]
            centre = (int(round(placement.center[0])), int(round(placement.center[1])))
            try:
                cloned = cv2.seamlessClone(
                    source,
                    (np.clip(base, 0, 1) * 255).astype(np.uint8),
                    inner,
                    centre,
                    cv2.NORMAL_CLONE,
                ).astype(np.float32) / 255.0
            except cv2.error as error:
                raise PlacementOutOfBoundsError(
                    "OpenCV could not blend the band-aid into this frame "
                    f"(seamlessClone: {error.err.strip() if error.err else 'unknown'})"
                ) from error
            weight = float(np.clip(config.clone_weight, 0.0, 1.0))
            result = cloned * weight + result * (1.0 - weight)

    return BlendResult(
        image=(np.clip(result, 0.0, 1.0) * 255).astype(np.uint8),
        alpha=alpha,
        footprint=footprint,
        warnings=tuple(warnings),
    )
