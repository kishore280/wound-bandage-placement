"""Shared fixtures: a drawn arm with a known wound, written to disk once per session."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from wound_bandage.imageio import save_image  # noqa: E402
from wound_bandage.synthetic import render_arm_photo  # noqa: E402


@pytest.fixture(scope="session")
def synthetic_pair() -> tuple[np.ndarray, np.ndarray]:
    """A drawn arm photo and the wound mask it was drawn with."""
    return render_arm_photo()


@pytest.fixture(scope="session")
def synthetic_path(synthetic_pair, tmp_path_factory) -> Path:
    image, _ = synthetic_pair
    target = tmp_path_factory.mktemp("sample") / "arm.png"
    save_image(target, image)
    return target
