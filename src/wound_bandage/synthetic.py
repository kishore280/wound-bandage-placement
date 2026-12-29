"""A synthetic arm photo with a known wound mask.

The tests and the CI run need a case where the right answer is known, and a real
photograph cannot provide that. This draws a shaded skin-toned band, a wound with
an irregular boundary, and returns the mask the wound actually occupies, so the
segmentation numbers in the report are accuracy rather than agreement.
"""

from __future__ import annotations

import cv2
import numpy as np


def render_arm_photo(
    height: int = 1000,
    width: int = 800,
    seed: int = 7,
    wound_center: tuple[float, float] | None = None,
    wound_radius: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(image, wound_mask)`` for a drawn arm with one wound."""
    rng = np.random.default_rng(seed)
    centre = wound_center or (0.52 * width, 0.45 * height)
    radius = wound_radius or 0.055 * min(height, width)

    background = np.zeros((height, width, 3), np.float32)
    gradient = np.linspace(0.10, 0.24, height, dtype=np.float32)[:, None]
    background[:] = np.dstack([gradient, gradient * 1.02, gradient * 1.05])
    background += rng.normal(0.0, 0.012, background.shape).astype(np.float32)

    arm_left, arm_right = 0.16 * width, 0.90 * width
    xs = np.arange(width, dtype=np.float32)[None, :]
    across = np.clip((xs - arm_left) / (arm_right - arm_left), 0.0, 1.0)
    # A limb is lit across its width: bright near the front, falling off at the edges.
    shading = 0.72 + 0.36 * np.sin(np.pi * across)
    skin = np.array([0.66, 0.74, 0.86], dtype=np.float32)
    arm = skin[None, None, :] * shading[..., None]
    arm = np.repeat(arm, height, axis=0)
    arm += rng.normal(0.0, 0.015, arm.shape).astype(np.float32)

    arm_mask = np.zeros((height, width), np.float32)
    arm_mask[:, int(arm_left) : int(arm_right)] = 1.0
    arm_mask = cv2.GaussianBlur(arm_mask, (0, 0), 6.0)[..., None]

    image = background * (1.0 - arm_mask) + arm * arm_mask

    for _ in range(int(0.0004 * width * height)):
        x = int(rng.uniform(arm_left + 4, arm_right - 4))
        y = int(rng.uniform(0, height - 6))
        length = int(rng.uniform(4, 11))
        cv2.line(image, (x, y), (x + int(rng.integers(-2, 3)), y + length),
                 (0.20, 0.22, 0.28), 1)

    angle = np.linspace(0.0, 2.0 * np.pi, 240, endpoint=False)
    radial = 1.0 + 0.22 * np.sin(3.0 * angle + 0.7) + 0.12 * np.sin(7.0 * angle + 1.9)
    points = np.stack(
        [centre[0] + radius * radial * np.cos(angle), centre[1] + radius * radial * np.sin(angle)],
        axis=1,
    ).astype(np.int32)

    wound_mask = np.zeros((height, width), np.uint8)
    cv2.fillPoly(wound_mask, [points], 1)
    rim = cv2.GaussianBlur(wound_mask.astype(np.float32), (0, 0), 2.5)[..., None]

    wound_layer = np.zeros((height, width, 3), np.float32)
    wound_layer[:] = np.array([0.28, 0.30, 0.72], dtype=np.float32)
    depth = cv2.GaussianBlur(wound_mask.astype(np.float32), (0, 0), radius * 0.45)[..., None]
    wound_layer = wound_layer * (0.78 + 0.30 * depth)
    wound_layer += rng.normal(0.0, 0.02, wound_layer.shape).astype(np.float32)

    image = image * (1.0 - rim) + wound_layer * rim
    image = cv2.GaussianBlur(np.clip(image, 0.0, 1.0), (3, 3), 0)
    return (image * 255).astype(np.uint8), wound_mask * 255
