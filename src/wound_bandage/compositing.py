"""Making the band-aid sit on the skin instead of on top of the photo.

The stages run in a fixed order, and the order is most of the quality:

1. black level, so the patch's darkest tone matches the plate's darkest tone;
2. colour and light match, chroma by Reinhard mean/std transfer and luminance by
   a clamped ratio against the arm's own low frequency;
3. shadow, as three passes rather than one drop shadow;
4. grain, matched to the plate's noise so the patch is not suspiciously clean;
5. edge, feathered with the patch's own colour extended into the rim.

A Poisson blend is available but off by default: an opaque fabric patch has no
gradient worth preserving, and a tight Poisson mask ghosts the border.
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


def warp_bandage(
    sprite: np.ndarray,
    placement: Placement,
    image_shape: tuple[int, int],
    taper: float,
) -> np.ndarray:
    """Perspective-warp the sprite onto the placement quad.

    The far edge is pulled in by ``taper`` so the dressing follows a curved limb
    instead of lying flat, which a plain affine rotation cannot do. A full
    thin-plate spline would bend the edges further; the taper is enough here and
    keeps the dependency list to numpy and OpenCV.
    """
    sprite_h, sprite_w = sprite.shape[:2]
    source = np.array(
        [[0, 0], [sprite_w, 0], [sprite_w, sprite_h], [0, sprite_h]], dtype=np.float32
    )
    centre = np.array(placement.center, dtype=np.float32)
    taper = float(np.clip(taper, 0.0, 0.45))
    # The far edge is narrowed along the band-aid's own width only. Pulling its
    # corners toward the centre instead would shorten the strip as well, which
    # clips the ends of a long wound.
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
    matrix = cv2.getPerspectiveTransform(source, destination)
    height, width = image_shape[:2]
    return cv2.warpPerspective(
        sprite,
        matrix,
        (width, height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0.0, 0.0, 0.0, 0.0),
    )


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
    """Reinhard mean/std transfer on the a* and b* channels only."""
    if not config.match_chroma:
        return patch
    patch_lab = cv2.cvtColor(np.clip(patch, 0.0, 1.0), cv2.COLOR_BGR2LAB)
    plate_lab = cv2.cvtColor(np.clip(plate, 0.0, 1.0), cv2.COLOR_BGR2LAB)
    inside = footprint > 0
    if inside.sum() < 8 or ring.sum() < 8:
        return patch
    for channel in (1, 2):
        patch_values = patch_lab[..., channel][inside]
        ring_values = plate_lab[..., channel][ring]
        patch_std = float(patch_values.std())
        ring_std = float(ring_values.std())
        # Clamped hard: a plaster is its own colour, and a wide gain would tint
        # the pad toward skin until it stopped reading as a dressing.
        scale = float(np.clip(ring_std / patch_std, 0.72, 1.18)) if patch_std > _EPS else 1.0
        shifted = (patch_lab[..., channel] - float(patch_values.mean())) * scale
        target = shifted + float(ring_values.mean())
        strength = float(np.clip(config.chroma_strength, 0.0, 1.0))
        patch_lab[..., channel] = patch_lab[..., channel] + strength * (
            target - patch_lab[..., channel]
        )
    return np.clip(cv2.cvtColor(patch_lab, cv2.COLOR_LAB2BGR), 0.0, 1.0)


def match_luminance(
    patch: np.ndarray,
    plate: np.ndarray,
    footprint: np.ndarray,
    config: BlendConfig,
) -> np.ndarray:
    """Multiply the patch by the arm's relative low-frequency light.

    The ratio is taken against the patch's own mean, not the arm's absolute
    brightness: a dressing is brighter than skin, and matching absolute
    luminance would turn a white pad into a skin-coloured patch. The ratio is
    clamped so a dark crease cannot blow the patch up.
    """
    patch_lab = cv2.cvtColor(np.clip(patch, 0.0, 1.0), cv2.COLOR_BGR2LAB)
    plate_lab = cv2.cvtColor(np.clip(plate, 0.0, 1.0), cv2.COLOR_BGR2LAB)
    inside = footprint > 0
    if inside.sum() < 8:
        return patch
    area = float(inside.sum())
    sigma = max(3.0, 0.10 * float(np.sqrt(area)))
    plate_low = cv2.GaussianBlur(plate_lab[..., 0], (0, 0), sigma)
    reference = float(np.median(plate_low[inside]))
    if reference <= _EPS:
        return patch
    ratio = np.clip(plate_low / reference, *config.luminance_clamp)
    strength = float(np.clip(config.shading_strength, 0.0, 1.0))
    patch_lab[..., 0] = patch_lab[..., 0] * np.power(ratio, strength)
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
    # The plate's darkest skin pixel is still lit skin, so it is darkened further:
    # a shadow that is merely "less bright skin" does not read as a shadow at all.
    return np.clip(plate[darkest].reshape(-1, 3).mean(axis=0) * 0.45, 0.01, 0.35)


def build_shadow(
    plate: np.ndarray,
    footprint: np.ndarray,
    placement: Placement,
    config: BlendConfig,
) -> np.ndarray:
    """Three passes: a tight contact shadow, a cast shadow and a wide ambient pass."""
    height, width = plate.shape[:2]
    offset = max(1.0, config.cast_offset * placement.length)
    # Light from the upper left, so everything falls to the lower right.
    direction = np.array([0.72, 0.69], dtype=np.float32)

    binary = (footprint > 0).astype(np.float32)

    def shifted_and_blurred(dx: float, dy: float, sigma: float) -> np.ndarray:
        matrix = np.float32([[1, 0, dx], [0, 1, dy]])
        moved = cv2.warpAffine(binary, matrix, (width, height))
        return cv2.GaussianBlur(moved, (0, 0), max(0.4, sigma))

    contact = shifted_and_blurred(direction[0] * 2.0, direction[1] * 2.0, 2.0)
    cast = shifted_and_blurred(
        direction[0] * offset, direction[1] * offset, 0.06 * placement.length
    )
    ambient = cv2.GaussianBlur(binary, (0, 0), max(2.0, 0.16 * placement.length))

    # The cast shadow fades with distance from the dressing instead of stopping.
    distance = cv2.distanceTransform((footprint == 0).astype(np.uint8), cv2.DIST_L2, 5)
    fade = np.clip(1.0 - distance / max(1.0, 2.4 * offset), 0.0, 1.0)
    cast = cast * fade

    combined = 1.0 - (
        (1.0 - config.contact_opacity * contact)
        * (1.0 - config.cast_opacity * cast)
        * (1.0 - config.ambient_opacity * ambient)
    )
    return np.clip(combined, 0.0, 1.0)


def add_grain(
    patch: np.ndarray,
    plate: np.ndarray,
    footprint: np.ndarray,
    ring: np.ndarray,
    seed: int = 0,
) -> np.ndarray:
    """Add noise at the plate's own level, so the patch is not cleaner than the photo."""
    if ring.sum() < 32:
        return patch
    values = _luminance(plate)
    residual = values - cv2.GaussianBlur(values, (0, 0), 1.5)
    sigma = float(residual[ring].std())
    if sigma <= 1e-4:
        return patch
    noise = np.random.default_rng(seed).normal(0.0, 1.0, patch.shape[:2]).astype(np.float32)
    # Grain amplitude is not constant with brightness: a sensor is noisier in the
    # shadows, so the noise is scaled by the patch's own local luminance.
    local = cv2.cvtColor(np.clip(patch, 0.0, 1.0), cv2.COLOR_BGR2LAB)[..., 0] / 100.0
    amplitude = sigma * (0.5 + local)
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
) -> BlendResult:
    """Warp, match and blend the sprite onto ``image``; returns a new image."""
    plate = image.astype(np.float32) / 255.0
    warped = warp_bandage(sprite, placement, image.shape, taper=0.08)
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
    warnings: list[str] = []

    patch = warped[..., :3]
    if config.soften_sigma > 0:
        patch = cv2.GaussianBlur(patch, (0, 0), float(config.soften_sigma))
    if config.match_black_level:
        patch = match_black_level(patch, plate, footprint, ring)
    patch = match_chroma(patch, plate, footprint, ring, config)
    patch = match_luminance(patch, plate, footprint, config)
    if config.add_grain:
        patch = add_grain(patch, plate, footprint, ring)
    patch = edge_extend(patch, footprint)

    alpha = feathered_alpha(footprint, config)

    shadow = build_shadow(plate, footprint, placement, config)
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
