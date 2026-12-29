"""WoundTrace: the pinned weights, the letterbox, the snap, and the shipped default.

The letterbox and the snap are the two places where a small mistake changes the
answer silently, so they are tested against arithmetic rather than against a
photograph: the used box has to keep the aspect ratio, and the snap has to stay
inside its window and inside the frame.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from wound_bandage.config import DetectionConfig, GateConfig, OnnxConfig, Settings
from wound_bandage.detect import detect, diagnose
from wound_bandage.detect_onnx import verify_weights
from wound_bandage.detect_trace import (
    MODEL_TRACE,
    _letterbox,
    _px_per_mm,
    grabcut_snap,
    wound_mask_trace,
)
from wound_bandage.errors import BandageError, ModelUnavailableError


def _weights_cached() -> bool:
    from wound_bandage.detect_onnx import weights_path

    return weights_path(OnnxConfig(), MODEL_TRACE).exists()


needs_weights = pytest.mark.skipif(
    not _weights_cached(), reason="WoundTrace weights are not cached on this machine"
)


def _skin(height=240, width=320) -> np.ndarray:
    image = np.zeros((height, width, 3), np.uint8)
    image[:] = (140, 160, 205)
    return image


def _with_blob(box=(120, 90, 60, 50)) -> np.ndarray:
    image = _skin()
    x, y, w, h = box
    cv2.rectangle(image, (x, y), (x + w, y + h), (40, 45, 110), -1)
    return image


def test_the_weights_are_pinned_by_hash_and_size():
    """A download that is not byte-for-byte this artifact must never be used."""
    assert len(MODEL_TRACE.sha256) == 64
    assert MODEL_TRACE.size_bytes == 12_866_192
    assert MODEL_TRACE.input_size == 512
    # The commit is in the URL as well as the hash, so a force-push cannot change it.
    assert "a5726a2e67f073d6c3e17251807980485569ceb3" in MODEL_TRACE.url
    assert "MIT" in MODEL_TRACE.licence
    assert "non-commercial" in MODEL_TRACE.licence


def test_a_wrong_file_is_refused(tmp_path):
    wrong = tmp_path / MODEL_TRACE.filename
    wrong.write_bytes(b"not the weights")
    with pytest.raises(ModelUnavailableError, match="expected"):
        verify_weights(wrong, MODEL_TRACE)


def test_the_letterbox_keeps_the_aspect_ratio_and_pads_with_black():
    """A stretch would change the wound's shape, which is what the model segments."""
    image = np.full((300, 600, 3), 255, np.uint8)
    blob, used_h, used_w = _letterbox(image, 512)
    assert (used_h, used_w) == (256, 512)
    assert blob.shape == (1, 3, 512, 512)
    # White inside the used box normalises positive; the black padding below it
    # normalises negative, which is what proves the padding is there at all.
    assert float(blob[0, :, 10, 10].mean()) > 1.0
    assert float(blob[0, :, 500, 500].mean()) < -1.0


def test_the_letterbox_is_a_no_op_for_a_square_photo():
    image = np.full((512, 512, 3), 128, np.uint8)
    blob, used_h, used_w = _letterbox(image, 512)
    assert (used_h, used_w) == (512, 512)
    assert blob.shape == (1, 3, 512, 512)


def test_the_snap_returns_nothing_when_the_model_saw_nothing():
    image = _skin()
    empty = np.zeros(image.shape[:2], np.float32)
    assert grabcut_snap(image, empty, 2.0).sum() == 0


def test_the_snap_stays_inside_the_frame_and_near_the_proposal():
    image = _with_blob()
    probability = np.zeros(image.shape[:2], np.float32)
    probability[95:135, 125:175] = 0.95
    snapped = grabcut_snap(image, probability, 2.0)
    assert snapped.shape == probability.shape
    ys, xs = np.nonzero(snapped)
    assert len(xs) > 0
    # The window is the proposal plus a 10 mm pad; the snap cannot leave it.
    assert xs.min() >= 125 - round(10 * 2.0) - 1
    assert xs.max() <= 175 + round(10 * 2.0) + 1
    assert ys.min() >= 95 - round(10 * 2.0) - 1
    assert ys.max() <= 135 + round(10 * 2.0) + 1


def test_the_mask_thresholds_at_half():
    """The threshold is theirs: 0.5 on the sigmoid output, not a tuned number."""
    image = _with_blob()
    probability = np.zeros(image.shape[:2], np.float32)
    probability[95:135, 125:175] = 0.51
    probability[10:40, 10:40] = 0.49
    mask = wound_mask_trace(image, DetectionConfig(), probability)
    assert mask[110, 140] == 1
    assert mask[20, 20] == 0


def test_a_speck_smaller_than_the_post_processing_floor_is_dropped():
    image = _with_blob()
    probability = np.zeros(image.shape[:2], np.float32)
    probability[5:7, 5:7] = 0.9  # 4 px, under 0.02% of a 240x320 frame
    assert wound_mask_trace(image, DetectionConfig(), probability).sum() == 0


def test_px_per_mm_is_clamped_because_the_limb_ruler_can_fail():
    """The ring is in millimetres; a bad ruler must not become a bad window."""
    assert 0.5 <= _px_per_mm(_skin(), DetectionConfig()) <= 20.0


def test_the_snap_is_on_by_default():
    """It is what keeps the darkest clean hand in the web set under the area floor."""
    assert OnnxConfig().refine is True


def test_the_default_detector_is_trace_and_color_still_reaches_the_old_one():
    assert Settings().detection.mode == "trace"
    assert DetectionConfig(mode="color").mode == "color"
    assert DetectionConfig(mode="onnx").mode == "onnx"


def test_an_unknown_mode_names_the_three_choices():
    settings = Settings().with_overrides(detection=DetectionConfig(mode="magic"))
    with pytest.raises(BandageError, match="trace"):
        detect(np.zeros((64, 64, 3), np.uint8), settings)


@needs_weights
def test_the_real_model_places_on_a_labelled_wound():
    """One end-to-end check against the real weights, when they are present."""
    sample = Path(__file__).resolve().parents[1] / "samples/licensed/04_lower_leg_red_ulcer.jpg"
    if not sample.exists():  # pragma: no cover - samples are in the repo
        pytest.skip("sample not present")
    from wound_bandage.imageio import load_image

    detection = detect(load_image(sample), Settings())
    assert detection.source == "onnx:woundtrace"
    assert detection.coarse_mask.sum() > 0


@needs_weights
def test_the_real_model_refuses_clean_skin():
    """The healthy-skin negatives are the reason this model was chosen."""
    sample = Path(__file__).resolve().parents[1] / "samples/web/c03_arms_clean.jpg"
    if not sample.exists():  # pragma: no cover - samples are in the repo
        pytest.skip("sample not present")
    from wound_bandage.imageio import load_image, downscale

    image = downscale(load_image(sample), Settings().output_long_side)
    diagnosis = diagnose(image, Settings())
    assert diagnosis.accepted is False
    assert diagnosis.failure == "assertion"


@needs_weights
def test_the_seeded_path_uses_the_same_model():
    """A tap on the palm burn places, and the mask comes from the trace model."""
    from wound_bandage.imageio import load_image, downscale
    from wound_bandage.pipeline import _seeds_at_output_scale
    from wound_bandage.seed import seeded_wound_mask

    sample = Path(__file__).resolve().parents[1] / "samples/web/w04_palm_burn.jpg"
    if not sample.exists():  # pragma: no cover - samples are in the repo
        pytest.skip("sample not present")
    settings = Settings()
    full = load_image(sample)
    image = downscale(full, settings.output_long_side)
    scaled = _seeds_at_output_scale(settings, full.shape, image.shape)
    seeds = scaled.detection.seed_points
    seeded = seeded_wound_mask(
        image, seeds or ((490, 330),), 60.0, settings.detection
    )
    assert seeded.mask.sum() > 0
    assert seeded.source.startswith("seeded-")
