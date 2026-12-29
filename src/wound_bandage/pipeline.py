"""The whole job, from a photo on disk to a side-by-side image and a set of numbers."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .bandage import render_dressing
from .compositing import (
    composite,
    estimate_light_direction,
    light_in_sprite_frame,
    ring_mask,
)
from .config import Settings
from .detect import detect
from .errors import BandageError
from .geometry import (
    Placement,
    WoundGeometry,
    fit_inside,
    measure_wound,
    placement_mask,
    plan_placement,
)
from .imageio import downscale, load_image, save_image, side_by_side
from .mask import refine_mask
from .metrics import PlacementMetrics, RealismMetrics, placement_metrics, realism_metrics


@dataclass(frozen=True)
class PlacementResult:
    """Everything one run produced, before anything is written to disk."""

    original: np.ndarray
    image: np.ndarray
    compare: np.ndarray
    wound_mask: np.ndarray
    bandage_mask: np.ndarray
    placement: Placement
    geometry: WoundGeometry
    metrics: PlacementMetrics
    realism: RealismMetrics
    detector: str
    warnings: tuple[str, ...]


def run_placement(
    image: np.ndarray, settings: Settings, detection: object | None = None
) -> PlacementResult:
    """Detect the wound, plan the dressing, blend it in, and measure the result.

    ``detection`` lets a caller reuse one detection across several settings
    variants. Segmentation is the expensive part of a placement, and the variance
    grid changes placement and blending, not what the detector saw.
    """
    if detection is None:
        detection = detect(image, settings)
    warnings: list[str] = []

    wound_mask, _ = refine_mask(image, detection.box, settings.mask, detection.coarse_mask)
    geometry = measure_wound(wound_mask)
    placement = plan_placement(
        geometry, settings.placement, image.shape, detection.arm_width_px
    )
    placement = fit_inside(placement, image.shape, settings.placement.margin_px)
    # The millimetre sizing reads the limb's width as 80 mm. When the limb fills
    # the frame, that says the photograph is about 80 mm across, which is only
    # true of a full-frame arm photo and not of a close crop.
    if float((detection.limb_mask > 0).mean()) >= 0.95:
        warnings.append(
            "the limb fills the frame, so the 80 mm sizing assumption makes the "
            "dressing large: this photo is probably a close crop rather than a "
            "whole limb"
        )

    # A dressing wider than the limb hangs off its edge. Shrink until nearly all of
    # it is on skin, which is what a person applying it would do.
    if detection.limb_mask is not None and detection.limb_mask.any():
        for _ in range(5):
            footprint = placement_mask(placement, image.shape) > 0
            on_skin = float((footprint & (detection.limb_mask > 0)).sum()) / max(
                int(footprint.sum()), 1
            )
            if on_skin >= 0.97:
                break
            placement = fit_inside(
                placement.scaled(0.88), image.shape, settings.placement.margin_px
            )
            warnings.append(
                f"band-aid shrunk to stay on the arm (only {on_skin:.0%} of it was on skin)"
            )

        if on_skin < 0.35:
            from .errors import NoSkinFoundError

            raise NoSkinFoundError(
                f"the detected region sits mostly off skin ({on_skin:.0%} skin overlap); "
                "refusing to place a band-aid on background or shadow"
            )

    light = estimate_light_direction(image.astype(np.float32) / 255.0, wound_mask)
    depth: np.ndarray | None = None
    try:
        from .depth import detect_narrow_limb_wrap, estimate_depth

        depth = estimate_depth(image, settings.detection.onnx)
    except BandageError as error:
        warnings.append(f"depth map skipped: {error}")

    if depth is not None:
        wrap = detect_narrow_limb_wrap(
            depth, wound_mask, geometry.center, geometry.length, geometry.width
        )
        if wrap is not None:
            from .geometry import rect_corners

            wrap_angle, cross_span, _ = wrap
            # Band-aid wraps across the limb silhouette: length covers the cross
            # width plus wrap margin; width covers the wound span along the limb.
            ys, xs = np.nonzero(wound_mask > 0)
            rad = np.deg2rad(wrap_angle)
            # Project wound pixels onto the wrap (length) and limb (width) axes.
            ux, uy = np.cos(rad), np.sin(rad)
            vx, vy = -np.sin(rad), np.cos(rad)
            dx = xs.astype(np.float32) - geometry.center[0]
            dy = ys.astype(np.float32) - geometry.center[1]
            span_u = float((dx * ux + dy * uy).max() - (dx * ux + dy * uy).min())
            span_v = float((dx * vx + dy * vy).max() - (dx * vx + dy * vy).min())
            wrap_length = max(cross_span * 1.32, span_u * 1.35)
            wrap_width = max(span_v * 1.28, wrap_length * 0.65)
            # Recentre vertically on the wound's true centroid along the wrap axis.
            wrap_placement = Placement(
                center=geometry.center,
                length=wrap_length,
                width=wrap_width,
                angle_deg=wrap_angle,
                corners=rect_corners(geometry.center, wrap_length, wrap_width, wrap_angle),
            )
            placement = fit_inside(wrap_placement, image.shape, settings.placement.margin_px)
            warnings.append(
                f"wrapped perpendicularly across narrow limb at {wrap_angle:.0f} deg "
                f"(cross-section {cross_span:.0f}px)"
            )

    sprite = render_dressing(
        placement.length,
        placement.width,
        settings.render,
        light_direction=light_in_sprite_frame(light, placement),
        pixel_scale=max(1.0, float(max(image.shape[:2])) / 1400.0),
    )
    blend = composite(
        image,
        sprite.sprite,
        placement,
        settings.blend,
        wound_mask,
        lift=sprite.lift,
        light=light,
        limb_mask=detection.limb_mask,
        depth=depth,
    )
    bandage_mask = blend.footprint
    metrics = placement_metrics(wound_mask, bandage_mask)
    ring = ring_mask(bandage_mask, max(4, int(0.12 * placement.length)), wound_mask)
    if depth is not None:
        from .depth import depth_foreground_mask

        fg_eval = ring & (depth_foreground_mask(depth, wound_mask, margin=0.14) > 0.5)
        if int(fg_eval.sum()) >= 64:
            ring = fg_eval
    realism = realism_metrics(blend.image, bandage_mask, ring)
    compare = side_by_side(image, blend.image)

    return PlacementResult(
        original=image,
        image=blend.image,
        compare=compare,
        wound_mask=wound_mask,
        bandage_mask=bandage_mask,
        placement=placement,
        geometry=geometry,
        metrics=metrics,
        realism=realism,
        detector=detection.source,
        warnings=tuple(warnings) + blend.warnings,
    )


def _seeds_at_output_scale(
    settings: Settings, full_shape: tuple[int, ...], image_shape: tuple[int, ...]
) -> Settings:
    """Seed points are given in the photograph's own pixels, as a user would click them.

    The pipeline works on a downscaled copy, so the points travel with it: a seed
    read off a 1600px photo must not land 200px away after a 1400px downscale.
    """
    seeds = settings.detection.seed_points
    if not seeds or full_shape[:2] == image_shape[:2]:
        return settings
    from dataclasses import replace

    scale = image_shape[1] / float(full_shape[1])
    return settings.with_overrides(
        detection=replace(
            settings.detection,
            seed_points=tuple((x * scale, y * scale) for x, y in seeds),
            seed_radius_px=settings.detection.seed_radius_px * scale,
        )
    )


def _mask_overlay(result: PlacementResult) -> np.ndarray:
    """Original with the wound tinted red and the band-aid footprint outlined."""
    overlay = result.original.astype(np.float32)
    wound = result.wound_mask > 0
    overlay[wound] = overlay[wound] * 0.45 + np.array([40.0, 40.0, 220.0]) * 0.55
    import cv2

    contours, _ = cv2.findContours(
        result.bandage_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    cv2.drawContours(overlay, contours, -1, (60.0, 220.0, 60.0), 2)
    return np.clip(overlay, 0, 255).astype(np.uint8)


def crop_around(
    image: np.ndarray, centre: tuple[float, float], size: float
) -> np.ndarray:
    """A square crop around a point, at the image's own pixel scale (1:1)."""
    height, width = image.shape[:2]
    half = int(max(32, min(size, min(height, width) / 2)))
    x0 = int(np.clip(centre[0] - half, 0, max(0, width - 2 * half)))
    y0 = int(np.clip(centre[1] - half, 0, max(0, height - 2 * half)))
    return image[y0 : y0 + 2 * half, x0 : x0 + 2 * half]


def process_file(
    image_path: str | Path,
    out_dir: str | Path,
    settings: Settings,
    label: str | None = None,
) -> dict[str, object]:
    """Run one photo end to end and write the comparison, the result and the mask."""
    path = Path(image_path)
    name = label or path.stem
    full = load_image(path)
    image = downscale(full, settings.output_long_side)
    settings = _seeds_at_output_scale(settings, full.shape, image.shape)
    result = run_placement(image, settings)

    target = Path(out_dir) / name
    written = {
        "compare": save_image(target / "compare.png", result.compare),
        "result": save_image(target / "result.png", result.image),
        "mask": save_image(target / "mask.png", _mask_overlay(result)),
        "crop": save_image(
            target / "crop.png",
            crop_around(
                result.image, result.placement.center, 1.15 * result.placement.length
            ),
        ),
    }
    summary = {
        "sample": name,
        "source": str(path),
        "detector": result.detector,
        "image_size": [int(image.shape[1]), int(image.shape[0])],
        "wound_center": [round(float(v), 1) for v in result.geometry.center],
        "wound_length_px": round(result.geometry.length, 1),
        "wound_width_px": round(result.geometry.width, 1),
        "wound_angle_deg": round(result.geometry.angle_deg, 1),
        "bandage_length_px": round(result.placement.length, 1),
        "bandage_width_px": round(result.placement.width, 1),
        "bandage_angle_deg": round(result.placement.angle_deg, 1),
        "metrics": asdict(result.metrics),
        "realism": asdict(result.realism),
        "warnings": list(result.warnings),
    }
    # Seam numbers at the photograph's own pixel scale. The composite is judged at
    # 1:1, and at display size a missing weave and a soft seam both average away,
    # which is exactly how the earlier rounds passed the numbers and failed the eye.
    if settings.native_metrics and max(full.shape[:2]) > 1.2 * settings.output_long_side:
        native = downscale(full, 4000)
        try:
            native_result = run_placement(native, settings)
        except BandageError as error:
            summary["realism_native"] = None
            summary["realism_native_error"] = str(error)
        else:
            summary["realism_native"] = asdict(native_result.realism)
            summary["native_size"] = [int(native.shape[1]), int(native.shape[0])]
            written["crop_native"] = save_image(
                target / "crop_native.png",
                crop_around(
                    native_result.image,
                    native_result.placement.center,
                    1.15 * native_result.placement.length,
                ),
            )
    summary_path = target / "metrics.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    written["metrics"] = summary_path
    summary["paths"] = {key: str(value) for key, value in written.items()}
    return summary
