"""The variance grid behind the test report.

Each variant changes one thing, so the report shows what that one thing costs:
how much wound it leaves uncovered, how much skin it covers needlessly, and how
far the mask moves. Nothing here is a knob the demo needs; it is evidence.
"""

from __future__ import annotations

from dataclasses import replace

from .config import Settings


def build_variants(base: Settings) -> dict[str, Settings]:
    """Return the named settings variants, baseline first."""
    return {
        "baseline": base,
        "tight-coverage": base.with_overrides(
            placement=replace(base.placement, min_cover_factor=1.10, max_cover_factor=1.40)
        ),
        "loose-coverage": base.with_overrides(
            placement=replace(base.placement, min_cover_factor=1.80, max_cover_factor=3.00)
        ),
        "rotated-15": base.with_overrides(
            placement=replace(base.placement, rotation_offset_deg=15.0)
        ),
        "no-shadow": base.with_overrides(
            blend=replace(
                base.blend, contact_opacity=0.0, cast_opacity=0.0, ambient_opacity=0.0
            )
        ),
        "flat-edge": base.with_overrides(
            blend=replace(base.blend, feather_erode_px=1, feather_blur_sigma=0.5)
        ),
        "poisson": base.with_overrides(blend=replace(base.blend, seamless_clone=True)),
        # The mask variants vary the detector that is actually in use: the
        # segmentation model's own threshold. The colour detector's score
        # parameters no longer reach a decision, so varying them would print two
        # rows identical to the baseline.
        "loose-mask": base.with_overrides(
            detection=replace(
                base.detection, onnx=replace(base.detection.onnx, threshold=0.35)
            )
        ),
        "tight-mask": base.with_overrides(
            detection=replace(
                base.detection, onnx=replace(base.detection.onnx, threshold=0.65)
            )
        ),
    }
