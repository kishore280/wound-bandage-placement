"""End to end: a photo in, a placed band-aid and a set of numbers out."""

from __future__ import annotations

from pathlib import Path

from wound_bandage.config import Settings
from wound_bandage.imageio import HEADER_HEIGHT
from wound_bandage.pipeline import process_file, run_placement


def test_run_placement_covers_the_wound(synthetic_pair, colour_settings):
    image, _ = synthetic_pair
    result = run_placement(image, colour_settings)
    assert result.bandage_mask.sum() > 0
    assert result.metrics.exposed_fraction < 0.25
    assert result.metrics.coverage_index < 3.5


def test_compare_image_is_a_labelled_side_by_side(synthetic_pair, colour_settings):
    image, _ = synthetic_pair
    result = run_placement(image, colour_settings)
    assert result.compare.shape[0] == image.shape[0] + HEADER_HEIGHT
    assert result.compare.shape[1] == image.shape[1] * 2 + 6


def test_process_file_writes_compare_result_mask_and_metrics(
    synthetic_path, tmp_path, colour_settings
):
    summary = process_file(synthetic_path, tmp_path, colour_settings)
    for key in ("compare", "result", "mask", "metrics"):
        assert Path(summary["paths"][key]).exists()
    assert summary["metrics"]["coverage_index"] > 0
