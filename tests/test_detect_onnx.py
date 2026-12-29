"""The segmentation detector: assertions, weight handling, and no silent fallback."""

from __future__ import annotations

import numpy as np
import pytest

from wound_bandage.config import DetectionConfig, GateConfig, OnnxConfig, Settings
from wound_bandage.detect import detect
from wound_bandage.detect_onnx import (
    MODEL,
    ModelSpec,
    _mask_from_probability,
    assert_plausible,
    detect_wound_onnx,
    ensure_weights,
    verify_weights,
    weights_path,
)
from wound_bandage.errors import ImplausibleMaskError, ModelUnavailableError


def _blob(shape=(400, 400), box=(180, 180, 60, 60), value=1) -> np.ndarray:
    mask = np.zeros(shape, np.uint8)
    x, y, w, h = box
    mask[y : y + h, x : x + w] = value
    return mask


def test_a_plausible_blob_passes():
    assert_plausible(_blob(), GateConfig())


def test_an_empty_mask_is_refused_with_the_reason():
    with pytest.raises(ImplausibleMaskError, match="marked nothing"):
        assert_plausible(np.zeros((400, 400), np.uint8), GateConfig())


def test_a_speck_is_refused_as_noise():
    mask = np.zeros((400, 400), np.uint8)
    mask[10:18, 10:18] = 1  # 64px, well under the 300px minimum
    with pytest.raises(ImplausibleMaskError, match="noise, not a wound"):
        assert_plausible(mask, GateConfig())


def test_a_mask_covering_the_frame_is_refused():
    with pytest.raises(ImplausibleMaskError, match="whole limb or"):
        assert_plausible(np.full((400, 400), 1, np.uint8), GateConfig())


def test_a_mask_running_into_the_frame_edge_is_refused():
    mask = _blob(box=(0, 180, 60, 60))
    with pytest.raises(ImplausibleMaskError, match="frame edge"):
        assert_plausible(mask, GateConfig())


def test_several_unrelated_regions_are_refused():
    mask = _blob()
    # A second, equal-sized region: the largest is no longer most of the mask.
    mask[40:100, 40:100] = 1
    with pytest.raises(ImplausibleMaskError, match="separate regions"):
        assert_plausible(mask, GateConfig())


def test_a_small_secondary_region_is_tolerated():
    mask = _blob()
    mask[40:52, 40:52] = 1  # 144px against 3600: a fragment, not a second wound
    assert_plausible(mask, GateConfig())


def test_the_threshold_keeps_one_blob_and_fills_it():
    probability = np.zeros((100, 100), np.float32)
    probability[30:70, 30:70] = 0.9
    probability[40:50, 40:50] = 0.1  # a hole inside the mask
    probability[2:6, 2:6] = 0.8  # a small separate region
    mask = _mask_from_probability(probability, 0.5)
    assert mask[45, 45] == 1  # the hole is filled
    assert mask[3, 3] == 0  # the stray region is dropped


def test_missing_weights_raise_instead_of_falling_back(tmp_path):
    settings = Settings().with_overrides(
        detection=DetectionConfig(
            mode="onnx",
            onnx=OnnxConfig(
                model_dir=str(tmp_path), model_url=(tmp_path / "absent.onnx").as_uri()
            ),
        )
    )
    image = np.zeros((200, 200, 3), np.uint8)
    with pytest.raises(ModelUnavailableError):
        detect(image, settings)


def test_a_wrong_sized_weight_file_is_refused(tmp_path):
    path = tmp_path / MODEL.filename
    path.write_bytes(b"not the model")
    with pytest.raises(ModelUnavailableError, match="bytes, expected"):
        verify_weights(path)


def test_a_hash_mismatch_is_refused(tmp_path, monkeypatch):
    payload = b"x" * 128
    path = tmp_path / "weights.onnx"
    path.write_bytes(payload)
    spec = ModelSpec(
        name="stub",
        filename="weights.onnx",
        url="file:///none",
        sha256="0" * 64,
        size_bytes=len(payload),
        input_size=320,
        licence="MIT",
        source="-",
        provenance="-",
    )
    monkeypatch.setattr("wound_bandage.detect_onnx.MODEL", spec)
    with pytest.raises(ModelUnavailableError, match="hashes to"):
        verify_weights(path)


def test_a_downloaded_file_is_verified_before_it_is_used(tmp_path, monkeypatch):
    import hashlib

    payload = b"pretend weights" * 8
    source = tmp_path / "source.onnx"
    source.write_bytes(payload)
    spec = ModelSpec(
        name="stub",
        filename="cached.onnx",
        url=source.as_uri(),
        sha256=hashlib.sha256(payload).hexdigest(),
        size_bytes=len(payload),
        input_size=320,
        licence="MIT",
        source="-",
        provenance="-",
    )
    monkeypatch.setattr("wound_bandage.detect_onnx.MODEL", spec)
    config = OnnxConfig(model_dir=str(tmp_path / "cache"), model_url=source.as_uri())
    path = ensure_weights(config)
    assert path.read_bytes() == payload
    assert not path.with_suffix(path.suffix + ".part").exists()


def test_the_default_detector_is_woundtrace():
    """WoundTrace is the shipped default; V6 stays selectable for the comparison."""
    assert Settings().detection.mode == "trace"


def test_an_unknown_mode_is_an_error():
    from wound_bandage.errors import BandageError

    settings = Settings().with_overrides(detection=DetectionConfig(mode="magic"))
    with pytest.raises(BandageError, match="unknown detector mode"):
        detect(np.zeros((64, 64, 3), np.uint8), settings)


@pytest.mark.skipif(
    not weights_path(OnnxConfig()).exists(),
    reason="segmentation weights are not cached on this machine",
)
def test_the_real_model_finds_a_wound_in_the_labelled_sample():
    """One end-to-end check against the real weights, when they are present."""
    from pathlib import Path

    from wound_bandage.imageio import load_image

    sample = Path(__file__).resolve().parents[1] / "samples/licensed/04_lower_leg_red_ulcer.jpg"
    if not sample.exists():  # pragma: no cover - samples are in the repo
        pytest.skip("sample not present")
    detection = detect_wound_onnx(load_image(sample), DetectionConfig(), GateConfig())
    assert detection.coarse_mask.sum() > 0
    assert detection.source.startswith("onnx:")
