"""The whole job, from a photo on disk to a side-by-side image and a set of numbers."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .bandage import render_bandage
from .compositing import composite, ring_mask
from .config import Settings
from .detect_color import detect_wound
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


def run_placement(image: np.ndarray, settings: Settings) -> PlacementResult:
    """Detect the wound, plan the dressing, blend it in, and measure the result."""
    if settings.detection.mode == "model":
        from .detect_model import detect_wound_model

        detection = detect_wound_model(image, settings.detection)
    elif settings.detection.mode == "color":
        detection = detect_wound(image, settings.detection, settings.gates)
    else:
        raise BandageError(
            f"unknown detector mode {settings.detection.mode!r}; use 'color' or 'model'"
        )

    wound_mask, _ = refine_mask(image, detection.box, settings.mask, detection.coarse_mask)
    geometry = measure_wound(wound_mask)
    placement = plan_placement(
        geometry, settings.placement, image.shape, detection.arm_width_px
    )
    placement = fit_inside(placement, image.shape, settings.placement.margin_px)
    warnings: list[str] = []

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

    sprite = render_bandage(placement.length, placement.width, settings.render)
    blend = composite(image, sprite, placement, settings.blend, wound_mask)
    bandage_mask = blend.footprint
    metrics = placement_metrics(wound_mask, bandage_mask)
    ring = ring_mask(bandage_mask, max(4, int(0.12 * placement.length)), wound_mask)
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


def process_file(
    image_path: str | Path,
    out_dir: str | Path,
    settings: Settings,
    label: str | None = None,
) -> dict[str, object]:
    """Run one photo end to end and write the comparison, the result and the mask."""
    path = Path(image_path)
    name = label or path.stem
    image = downscale(load_image(path), settings.output_long_side)
    result = run_placement(image, settings)

    target = Path(out_dir) / name
    written = {
        "compare": save_image(target / "compare.png", result.compare),
        "result": save_image(target / "result.png", result.image),
        "mask": save_image(target / "mask.png", _mask_overlay(result)),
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
    summary_path = target / "metrics.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    written["metrics"] = summary_path
    summary["paths"] = {key: str(value) for key, value in written.items()}
    return summary
