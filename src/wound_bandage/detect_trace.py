"""WoundTrace: the default wound segmenter, and the one that was trained for casual photos.

The first model this project shipped (WoundVision V6, :mod:`wound_bandage.detect_onnx`)
was trained on clinical ulcer beds. It segments those well and does not recognise a
casual abrasion or a drop of blood at any resolution, which is measured in the README.
WoundTrace (github.com/woooj02/woundtrace) was trained for the gap: FUSeg 2021, the
smartphone wound cohort CO2Wounds-V2, 1,242 healthy-feet photographs as explicit
no-wound negatives, and 500 synthetic photographs. Its model card reports held-back
Dice 0.905 and, on its own held-out healthy set, no outline on any of 1,378 photos.

Three things are deliberately copied from their inference code rather than
re-derived, because the input pipeline has to match training:

* **letterbox to 512**, aspect preserved and anchored top-left on a black square, not
  a stretch. A stretch changes the shape of the wound, which is the thing being
  segmented;
* **ImageNet mean and standard deviation** after a 1/255 scale and an RGB swap;
* **the logit is clipped to ±30** before the sigmoid, then the probability map is
  resized back to the photo, and the threshold is 0.5 on that probability.

On top of the model's own outline there is an optional GrabCut snap, which is also
theirs: the model's probability map seeds GrabCut (sure wound above 0.9, likely wound
above 0.5, likely skin from 0.1, background beyond an 8 mm ring) so the boundary
follows the colour edge at full resolution. They measured 0.800 to 0.819 Dice from
it. It can be switched off (``--no-refine``) so its effect on these photographs is
measured rather than assumed.

The weights are not in this repository. They are downloaded on first use and checked
against a pinned SHA-256 and byte size. The repository is MIT; the weights are
non-commercial, because part of their training data (CO2Wounds-V2) is CC BY-NC. That
is recorded in ``samples/licensed/LICENCES.md`` and in the README, and it is the
reason this detector is shipped for demonstration rather than for use on patients.
"""

from __future__ import annotations

import cv2
import numpy as np

from .config import DetectionConfig, GateConfig, OnnxConfig
from .detect_color import Detection
from .detect_onnx import (
    _limb_reference,
    ModelSpec,
    assert_plausible,
    ensure_weights,
    session_for,
)
from .detect_color import Diagnosis
from .errors import ImplausibleMaskError
from .gates import GateResult
from .mask import fill_holes

# wooojo02/woundtrace at a5726a2e67f073d6c3e17251807980485569ceb3. The commit is
# pinned in the URL as well as the hash, so a force-push to their main cannot change
# what this download means.
MODEL_TRACE = ModelSpec(
    name="WoundTrace wound_seg (LR-ASPP, MobileNetV3-Large, 512x512, 1 output channel)",
    filename="woundtrace_wound_seg.onnx",
    url=(
        "https://raw.githubusercontent.com/woooj02/woundtrace/"
        "a5726a2e67f073d6c3e17251807980485569ceb3/app/models/wound_seg.onnx"
    ),
    sha256="208c9373b7962878fa30fa671c439a06e41a9105c8b697f899b81abc7353ff3a",
    size_bytes=12866192,
    input_size=512,
    licence="repository MIT; weights non-commercial (training data includes CC BY-NC 3.0)",
    source="https://github.com/woooj02/woundtrace",
    provenance=(
        "FUSeg 2021 train split (729), CO2Wounds-V2 train split (437, CC BY-NC 3.0), "
        "1,242 healthy-feet photographs from the lower-limb dataset "
        "(hsj38fwnvr v3, CC BY 4.0) as explicit no-wound negatives, and 500 synthetic "
        "photographs; 10% of each real set held back to choose the epoch"
    ),
)

_MEAN = np.array([0.485, 0.456, 0.406], np.float32).reshape(3, 1, 1)
_STD = np.array([0.229, 0.224, 0.225], np.float32).reshape(3, 1, 1)

# The limb is assumed to be 80 mm across for the dressing's millimetre sizing, and
# the GrabCut ring is measured in millimetres too, so the same assumption gives the
# pixels per millimetre. Clamped, because the ruler is a skin band and can fail.
_MIN_PX_PER_MM = 0.5
_MAX_PX_PER_MM = 20.0
_ASSUMED_LIMB_MM = 80.0


def _letterbox(image: np.ndarray, size: int) -> tuple[np.ndarray, int, int]:
    """The model's input: BGR uint8 in, a normalised NCHW blob and the used box out."""
    height, width = image.shape[:2]
    scale = size / max(height, width)
    used_h, used_w = round(height * scale), round(width * scale)
    square = np.zeros((size, size, 3), np.uint8)
    square[:used_h, :used_w] = cv2.resize(
        image, (used_w, used_h), interpolation=cv2.INTER_AREA
    )
    rgb = cv2.cvtColor(square, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    normalised = (rgb.transpose(2, 0, 1) - _MEAN) / _STD
    return normalised[None].astype(np.float32), used_h, used_w


def wound_probability_trace(image: np.ndarray, config: OnnxConfig) -> np.ndarray:
    """Per-pixel wound probability at the photograph's own resolution."""
    session = session_for(config, MODEL_TRACE)
    size = int(MODEL_TRACE.input_size)
    blob, used_h, used_w = _letterbox(image, size)
    logit = session.run(None, {session.get_inputs()[0].name: blob})[0][0, 0]
    logit = np.clip(logit[:used_h, :used_w], -30.0, 30.0)
    probability = 1.0 / (1.0 + np.exp(-logit))
    return cv2.resize(
        probability.astype(np.float32),
        (image.shape[1], image.shape[0]),
        interpolation=cv2.INTER_LINEAR,
    )


def grabcut_snap(image: np.ndarray, probability: np.ndarray, px_per_mm: float) -> np.ndarray:
    """Snap the model's outline to the colour edge, seeded by its probabilities.

    This is the WoundTrace refinement step, kept in their terms: sure foreground above
    0.9, probable foreground above 0.5, probable background elsewhere inside the
    window, and definite background beyond an 8 mm ring around the proposal. Three
    GrabCut iterations, then the sure and probable foreground come back as the mask.
    """
    blob = (probability > 0.5).astype(np.uint8)
    if not blob.any():
        return blob
    x, y, w, h = cv2.boundingRect(blob)
    pad = round(10 * px_per_mm)
    x0, y0 = max(0, x - pad), max(0, y - pad)
    x1, y1 = min(image.shape[1], x + w + pad), min(image.shape[0], y + h + pad)
    window = probability[y0:y1, x0:x1]
    gc = np.full(window.shape, cv2.GC_PR_BGD, np.uint8)
    gc[window > 0.5] = cv2.GC_PR_FGD
    sure = cv2.erode((window > 0.9).astype(np.uint8), np.ones((3, 3), np.uint8))
    gc[sure > 0] = cv2.GC_FGD
    ring = max(1, round(8 * px_per_mm) | 1)
    far = cv2.dilate(blob[y0:y1, x0:x1], np.ones((ring, ring), np.uint8)) == 0
    gc[far] = cv2.GC_BGD
    bgd = np.zeros((1, 65), np.float64)
    fgd = np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(
            np.ascontiguousarray(image[y0:y1, x0:x1]),
            gc,
            None,
            bgd,
            fgd,
            3,
            cv2.GC_INIT_WITH_MASK,
        )
    except cv2.error:
        # GrabCut needs both classes present in the window; when it cannot run, the
        # model's own outline is the honest answer rather than a guess.
        return blob
    out = np.zeros(probability.shape, np.uint8)
    out[y0:y1, x0:x1] = np.isin(gc, (cv2.GC_FGD, cv2.GC_PR_FGD)).astype(np.uint8)
    return out


def _px_per_mm(image: np.ndarray, config: DetectionConfig) -> float:
    _, width, _ = _limb_reference(image, config)
    estimate = float(width) / _ASSUMED_LIMB_MM
    return float(min(_MAX_PX_PER_MM, max(_MIN_PX_PER_MM, estimate)))


def wound_mask_trace(
    image: np.ndarray, config: DetectionConfig, probability: np.ndarray | None = None
) -> np.ndarray:
    """The model's mask: threshold, optional GrabCut snap, small blobs dropped, holes filled."""
    if probability is None:
        probability = wound_probability_trace(image, config.onnx)
    mask = (probability > config.onnx.threshold).astype(np.uint8)
    if config.onnx.refine:
        mask = grabcut_snap(image, probability, _px_per_mm(image, config))
    # Their post-processing drops specks under 0.02% of the frame; the assertions
    # downstream are the stricter check, this only stops GrabCut from adding crumbs.
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    keep = [
        index
        for index in range(1, count)
        if stats[index, cv2.CC_STAT_AREA] >= 0.0002 * mask.size
    ]
    if keep:
        mask = np.isin(labels, keep).astype(np.uint8)
    else:
        mask = np.zeros_like(mask)
    return fill_holes(mask)


def detect_wound_trace(
    image: np.ndarray, config: DetectionConfig, gates: GateConfig
) -> Detection:
    """Segment the wound with WoundTrace, or raise with the reason."""
    probability = wound_probability_trace(image, config.onnx)
    mask = wound_mask_trace(image, config, probability)
    assert_plausible(mask, gates)
    ys, xs = np.nonzero(mask)
    box = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
    limb, width, _ = _limb_reference(image, config)
    return Detection(
        box=box,
        coarse_mask=mask * 255,
        score=probability,
        source="onnx:woundtrace",
        arm_width_px=width,
        limb_mask=limb,
    )


def diagnose_wound_trace(
    image: np.ndarray, config: DetectionConfig, gates: GateConfig
) -> Diagnosis:
    """The same segmentation, reported as a diagnosis instead of raised."""
    probability = wound_probability_trace(image, config.onnx)
    mask = wound_mask_trace(image, config, probability)
    _, _, skin_fraction = _limb_reference(image, config)
    pixels = int(mask.sum())
    area_fraction = pixels / float(image.shape[0] * image.shape[1])
    try:
        assert_plausible(mask, gates)
    except ImplausibleMaskError as error:
        return Diagnosis(
            skin_fraction=skin_fraction,
            threshold=config.onnx.threshold,
            candidate_count=1 if pixels else 0,
            best=GateResult(
                passed=False,
                area_fraction=area_fraction,
                red_excess=float("nan"),
                solidity=1.0,
                skin_border_overlap=0.0,
                touches_frame="frame edge" in str(error),
                reason=str(error),
            ),
            accepted=False,
            failure="assertion",
            message=str(error),
            candidate_mask=None if pixels == 0 else mask,
        )
    return Diagnosis(
        skin_fraction=skin_fraction,
        threshold=config.onnx.threshold,
        candidate_count=1,
        best=GateResult(
            passed=True,
            area_fraction=area_fraction,
            red_excess=float("nan"),
            solidity=1.0,
            skin_border_overlap=0.0,
            touches_frame=False,
            reason="",
        ),
        accepted=True,
        failure="",
        message="",
    )


__all__ = [
    "MODEL_TRACE",
    "detect_wound_trace",
    "diagnose_wound_trace",
    "grabcut_snap",
    "wound_mask_trace",
    "wound_probability_trace",
    "ensure_weights",
]
