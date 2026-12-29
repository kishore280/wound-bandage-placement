"""One place that decides which detector runs.

The default, and the only one the pipeline ships with, is the pretrained
segmentation model in :mod:`wound_bandage.detect_onnx`. There is no fallback: if
the weights cannot be fetched, the runtime is missing or the mask fails its
assertions, the run stops with the reason. A detector that quietly becomes a
different detector is worse than a refusal.

``--detector color`` still reaches the classical colour detector. It exists as a
demonstration of why the hand-rolled approach was dropped, it is documented as not
fit for use, and it is the only reason that code is still in the tree.
"""

from __future__ import annotations

from .config import Settings
from .detect_color import Detection, Diagnosis, detect_wound, diagnose_wound
from .detect_onnx import detect_wound_onnx, diagnose_wound_onnx
from .errors import BandageError
from .seed import detect_wound_seeded

__all__ = ["detect", "diagnose"]


def detect(image, settings: Settings) -> Detection:
    """Find the wound with the configured detector, or raise with the reason."""
    mode = settings.detection.mode
    if settings.detection.seed_points:
        # A tap beats guessing: the seed says where, the model says how big.
        return detect_wound_seeded(
            image,
            settings.detection.seed_points,
            settings.detection.seed_radius_px,
            settings.detection,
            settings.gates,
        )
    if mode == "onnx":
        return detect_wound_onnx(image, settings.detection, settings.gates)
    if mode == "color":
        return detect_wound(image, settings.detection, settings.gates)
    raise BandageError(
        f"unknown detector mode {mode!r}; use 'onnx' (default) or 'color'"
    )


def diagnose(image, settings: Settings) -> Diagnosis:
    """The same choice, reported instead of raised, for the licensed test set."""
    if settings.detection.mode == "onnx":
        return diagnose_wound_onnx(image, settings.detection, settings.gates)
    return diagnose_wound(image, settings.detection, settings.gates)
