"""WoundTrace: the wound segmenter trained on smartphone photos with healthy-skin negatives.

Three details are copied from the upstream inference code rather than re-derived,
because the input pipeline has to match training: letterbox to 512 with the aspect
ratio kept, ImageNet mean and standard deviation after a 1/255 scale and an RGB
swap, and the logit clipped to plus or minus 30 before the sigmoid. The threshold is
0.5 on that probability.

The weights are downloaded on first use and checked against a pinned SHA-256 and
byte size. The repository is MIT and the weights are non-commercial; see
``samples/licensed/LICENCES.md``.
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

# Pinned in the URL as well as the hash, so a force-push upstream cannot change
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

# The same 80 mm limb assumption that sizes the dressing gives the pixels per
# millimetre the GrabCut ring needs. Clamped: the ruler is a skin band and can fail.
_MIN_PX_PER_MM = 0.5
_MAX_PX_PER_MM = 20.0
_ASSUMED_LIMB_MM = 80.0


def _letterbox(image: np.ndarray, size: int) -> tuple[np.ndarray, int, int]:
    """Normalised NCHW blob, and the height and width actually used inside it."""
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
    """GrabCut seeded by the probability map: sure foreground above 0.9, background beyond an 8 mm ring."""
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
        # GrabCut needs both classes in the window; when it cannot run, keep the model's outline.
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
    """Threshold, optional snap, blobs under 0.02% of the frame dropped, holes filled."""
    if probability is None:
        probability = wound_probability_trace(image, config.onnx)
    mask = (probability > config.onnx.threshold).astype(np.uint8)
    if config.onnx.refine:
        mask = grabcut_snap(image, probability, _px_per_mm(image, config))
    # Stops GrabCut crumbs reaching the assertions, which are the stricter check.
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
    """A Detection, or ImplausibleMaskError with the assertion that failed."""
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
    """The same run as a Diagnosis, for the reports."""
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
