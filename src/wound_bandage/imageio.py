"""Reading, scaling and writing images."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .config import MIN_IMAGE_SIDE
from .errors import ImageReadError, ImageTooSmallError

HEADER_HEIGHT = 44


def load_image(path: str | Path) -> np.ndarray:
    """Load an image as BGR uint8, or raise a message the user can act on."""
    resolved = Path(path)
    if not resolved.exists():
        raise ImageReadError(f"image not found: {resolved}")
    if resolved.stat().st_size == 0:
        raise ImageReadError(f"image is empty: {resolved}")
    # imdecode rather than imread: imread silently fails on non-ASCII paths on
    # Windows, and the demo has to work wherever he records it.
    buffer = np.fromfile(str(resolved), dtype=np.uint8)
    image = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
    if image is None:
        raise ImageReadError(f"not a readable image: {resolved}")
    height, width = image.shape[:2]
    if min(height, width) < MIN_IMAGE_SIDE:
        raise ImageTooSmallError(
            f"{resolved.name} is {width}x{height}; the short side needs at least "
            f"{MIN_IMAGE_SIDE}px for a band-aid to be sized sensibly"
        )
    return image


def downscale(image: np.ndarray, long_side: int) -> np.ndarray:
    """Scale so the long side is at most ``long_side``, keeping the aspect ratio."""
    height, width = image.shape[:2]
    longest = max(height, width)
    if longest <= long_side:
        return image
    scale = long_side / longest
    return cv2.resize(
        image,
        (max(1, round(width * scale)), max(1, round(height * scale))),
        interpolation=cv2.INTER_AREA,
    )


def save_image(path: str | Path, image: np.ndarray) -> Path:
    """Write a BGR or BGRA image, creating parent directories as needed."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    suffix = target.suffix or ".png"
    ok, buffer = cv2.imencode(suffix, image)
    if not ok:
        raise ImageReadError(f"could not encode {target.name}")
    buffer.tofile(str(target))
    return target


def _label_strip(width: int, text: str) -> np.ndarray:
    strip = np.full((HEADER_HEIGHT, width, 3), 28, dtype=np.uint8)
    cv2.putText(
        strip,
        text,
        (12, HEADER_HEIGHT - 14),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (235, 235, 235),
        1,
        cv2.LINE_AA,
    )
    return strip


def side_by_side(
    original: np.ndarray,
    result: np.ndarray,
    labels: tuple[str, str] = ("original", "band-aid placed"),
) -> np.ndarray:
    """Put the two images next to each other under labelled header bars."""
    if original.shape != result.shape:
        raise ValueError("both images must share a shape")
    gap = 6
    height, width = original.shape[:2]
    panel = np.full((height + HEADER_HEIGHT, width, 3), 28, dtype=np.uint8)
    canvas = np.full((height + HEADER_HEIGHT, width * 2 + gap, 3), 28, dtype=np.uint8)
    for index, (image, label) in enumerate(zip((original, result), labels)):
        panel[HEADER_HEIGHT:] = image
        panel[:HEADER_HEIGHT] = _label_strip(width, label)
        left = index * (width + gap)
        canvas[:, left : left + width] = panel
    return canvas
