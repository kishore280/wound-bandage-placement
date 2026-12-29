"""Optional model path: a text-prompted box detector plus SAM.

This path is not exercised by the test suite, because it needs a few hundred
megabytes of weights and the tests have to run offline. It exists because the
classical detector cannot find a wound that is the same redness as the skin, and
because a text prompt generalises to other dressings the same way ("burn",
"bruise", "rash").

GroundingDINO is asked for the box, SAM turns a point inside that box into a
mask, and the shared refinement in :mod:`wound_bandage.mask` cleans it up. The
prompt point is the deepest point of the distance transform inside the box, not
the box centre: on a curved wound the centre can fall outside the wound.
"""

from __future__ import annotations

import cv2
import numpy as np

from .config import DetectionConfig
from .detect_color import Detection, arm_region, arm_width_px, skin_mask
from .errors import ModelUnavailableError, NoWoundFoundError
from .mask import distance_peak

_INSTALL_HINT = (
    "the model detector needs the optional dependencies: "
    "pip install -r requirements-model.txt (torch and transformers)"
)


def _load(config: DetectionConfig):
    try:
        import torch
        from transformers import (
            AutoModelForZeroShotObjectDetection,
            AutoProcessor,
            SamModel,
            SamProcessor,
        )
    except ImportError as error:  # pragma: no cover - depends on the environment
        raise ModelUnavailableError(f"{_INSTALL_HINT}; import failed: {error}") from error
    return torch, AutoProcessor, AutoModelForZeroShotObjectDetection, SamProcessor, SamModel


def detect_wound_model(image: np.ndarray, config: DetectionConfig) -> Detection:
    """Return a wound box and a SAM mask for it, using text-prompted detection."""
    torch, AutoProcessor, AutoModelForZeroShotObjectDetection, SamProcessor, SamModel = _load(
        config
    )

    processor = AutoProcessor.from_pretrained(config.model_id)
    detector = AutoModelForZeroShotObjectDetection.from_pretrained(config.model_id)
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    inputs = processor(images=rgb, text=f"{config.model_text}.", return_tensors="pt")
    with torch.no_grad():
        outputs = detector(**inputs)
    results = processor.post_process_grounded_object_detection(
        outputs,
        inputs.input_ids,
        box_threshold=config.box_threshold,
        text_threshold=config.box_threshold,
        target_sizes=[rgb.shape[:2]],
    )[0]
    if len(results["boxes"]) == 0:
        raise NoWoundFoundError(
            f"the detector found nothing for the prompt {config.model_text!r} above "
            f"{config.box_threshold:.2f}; try --box-threshold 0.2 or a different --model-text"
        )
    areas = [
        float((box[2] - box[0]) * (box[3] - box[1])) for box in results["boxes"].tolist()
    ]
    best = int(np.argmax(areas))
    x0, y0, x1, y1 = (int(round(float(v))) for v in results["boxes"][best].tolist())
    box = (max(0, x0), max(0, y0), min(image.shape[1], x1), min(image.shape[0], y1))

    prior = np.zeros(image.shape[:2], np.uint8)
    prior[box[1] : box[3], box[0] : box[2]] = 1
    point = distance_peak(prior)

    sam_processor = SamProcessor.from_pretrained(config.sam_model_id)
    sam = SamModel.from_pretrained(config.sam_model_id)
    sam_inputs = sam_processor(
        images=rgb, input_points=[[[list(point)]]], return_tensors="pt"
    )
    with torch.no_grad():
        sam_outputs = sam(**sam_inputs)
    masks = sam_processor.image_processor.post_process_masks(
        sam_outputs.pred_masks.cpu(),
        sam_inputs["original_sizes"].cpu(),
        sam_inputs["reshaped_input_sizes"].cpu(),
    )[0]
    scores = sam_outputs.iou_scores[0, 0].cpu().numpy()
    sam_mask = (masks[0, int(np.argmax(scores))].numpy() > 0.0).astype(np.uint8)
    sam_mask = cv2.morphologyEx(sam_mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    if sam_mask.sum() == 0:
        raise NoWoundFoundError("SAM returned an empty mask for the detected box")

    ys, xs = np.nonzero(sam_mask)
    tight_box = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
    return Detection(
        box=tight_box,
        coarse_mask=sam_mask * 255,
        score=np.zeros(image.shape[:2], np.float32),
        source=f"model:{config.model_id.split('/')[-1]}",
        arm_width_px=arm_width_px(skin_mask(image, config)),
        limb_mask=arm_region(skin_mask(image, config)),
    )
