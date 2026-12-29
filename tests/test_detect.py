"""Detection: finding the wound on a drawn arm, and refusing to invent one."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from wound_bandage.config import DetectionConfig, GateConfig, MaskConfig
from wound_bandage.detect_color import detect_wound, skin_mask
from wound_bandage.errors import ImageReadError, ImageTooSmallError, NoWoundFoundError
from wound_bandage.imageio import load_image, save_image
from wound_bandage.mask import refine_mask
from wound_bandage.metrics import iou


def test_detects_the_wound_on_a_drawn_arm(synthetic_pair):
    image, truth = synthetic_pair
    detection = detect_wound(image, DetectionConfig(), GateConfig())
    ys, xs = np.nonzero(truth)
    assert detection.box[0] <= xs.mean() <= detection.box[2]
    assert detection.box[1] <= ys.mean() <= detection.box[3]
    mask, _ = refine_mask(image, detection.box, MaskConfig(), detection.coarse_mask)
    assert iou(mask, truth) > 0.35


def test_skin_mask_finds_the_arm_on_a_drawn_arm(synthetic_pair):
    image, _ = synthetic_pair
    skin = skin_mask(image, DetectionConfig())
    assert 0.2 < (skin > 0).mean() < 0.95


def test_a_plain_arm_with_no_wound_raises():
    """A smooth skin-coloured arm with no lesion must not produce a wound."""
    rng = np.random.default_rng(11)
    height, width = 900, 700
    arm = np.zeros((height, width, 3), np.float32)
    across = np.linspace(0.0, 1.0, width, dtype=np.float32)
    shading = 0.72 + 0.30 * np.sin(np.pi * across)
    arm[:] = np.array([0.66, 0.74, 0.86], np.float32) * shading[None, :, None]
    arm += rng.normal(0.0, 0.01, arm.shape).astype(np.float32)
    clean = (np.clip(arm, 0.0, 1.0) * 255).astype(np.uint8)
    with pytest.raises(NoWoundFoundError):
        detect_wound(clean, DetectionConfig(), GateConfig())


def test_a_red_object_in_a_corner_is_rejected(synthetic_pair):
    image, _ = synthetic_pair
    blocked = image.copy()
    cv2.circle(blocked, (5, 5), 30, (40, 40, 180), -1)
    detection = detect_wound(blocked, DetectionConfig(), GateConfig())
    assert detection.box[0] > 40 and detection.box[1] > 40


def test_load_image_reports_a_missing_file(tmp_path):
    with pytest.raises(ImageReadError):
        load_image(tmp_path / "nope.jpg")


def test_load_image_reports_a_tiny_image(tmp_path):
    tiny = np.zeros((20, 20, 3), np.uint8)
    path = save_image(tmp_path / "tiny.png", tiny)
    with pytest.raises(ImageTooSmallError):
        load_image(path)
