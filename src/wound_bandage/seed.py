"""A seeded wound mask: the user taps the wound, the pipeline finds its boundary.

Automatic detection is the default and stays the default. It fails on casual
photographs of small wounds, and that failure was measured rather than assumed: the
segmentation model was trained on ulcer-type wound beds, and on a casual cut it
returns 0.05-0.20 probability even when it is handed a native-resolution crop
centred on the wound (see ``outputs/web_report.md``). No tiling or threshold change
recovers that honestly.

So this module adds the second path: the caller supplies a point on the wound, and
the boundary is found from that seed. It is deliberately not magic and it is
deliberately honest about which of three things happened:

* ``seeded-model`` - the segmentation model fired inside the crop around the seed
  and produced the mask;
* ``seeded-refinement`` - the model found nothing there, so the boundary came from
  a seeded GrabCut inside the same crop, gated by a measured colour difference
  between the seed patch and the skin around it;
* ``refused`` - neither produced a mask that contains the seed and looks like a
  wound, so nothing is placed. A seed on clean skin must refuse rather than dress
  it, and that case is tested.

The crop exists because the model works at 320x320: a window of a few hundred
pixels around the seed gives a small wound the pixels the whole-frame pass never
did. The window is sized from the seed radius, not tuned per photo.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .config import DetectionConfig, GateConfig
from .detect_color import Detection, arm_width_px, skin_mask
from .detect_onnx import _pass
from .detect_trace import wound_probability_trace
from .errors import ImplausibleMaskError, NoWoundFoundError
from .mask import fill_holes, largest_component

# How much a seeded patch has to differ from the skin around it before the
# refinement will call it a wound. CIEDE2000 units: about 8 is a difference you can
# see across a room, and it is the difference between "there is something here" and
# "this is a patch of arm". Measured values for the four web photographs that fail
# automatic detection are in outputs/web_report.md, alongside the value on clean
# skin, so the number can be argued with rather than taken on trust.
MIN_SEED_DELTA_E = 8.0


@dataclass(frozen=True)
class SeededMask:
    """The mask, where it came from, and the numbers behind the decision."""

    mask: np.ndarray
    source: str  # "seeded-model", "seeded-refinement"
    crop: tuple[int, int, int, int]
    seed: tuple[float, float]
    delta_e: float
    note: str


def _window(
    shape: tuple[int, int], seed: tuple[float, float], radius: float
) -> tuple[int, int, int, int]:
    """A square crop around the seed, big enough that the wound has real pixels.

    ``radius`` is the user's estimate of the wound's size, or a default derived from
    the frame. The window is six radii across: the wound then covers about a sixth
    of a 320px model input, which is a real object rather than a smudge, without
    handing the model a crop so tight that there is no surrounding skin to compare
    against.
    """
    height, width = shape[:2]
    side = int(round(12.0 * radius))
    # The window never exceeds the frame: a 160px floor on a 100px photograph would
    # put the crop outside the image.
    side = min(max(160, side), min(height, width))
    x, y = seed
    x0 = int(round(min(max(0.0, x - side / 2), width - side)))
    y0 = int(round(min(max(0.0, y - side / 2), height - side)))
    return x0, y0, x0 + side, y0 + side


def _delta_e(patch: np.ndarray, ring: np.ndarray) -> float:
    """CIEDE2000 between two sets of Lab pixels, as their mean colours."""
    if patch.size == 0 or ring.size == 0:
        return 0.0
    lab1 = patch.reshape(-1, 3).mean(axis=0)
    lab2 = ring.reshape(-1, 3).mean(axis=0)
    return float(_ciede2000(lab1, lab2))


def _ciede2000(lab1: np.ndarray, lab2: np.ndarray) -> float:
    """CIEDE2000 for two Lab triples, L in 0-100 and a,b centred on 0."""
    import math

    L1, a1, b1 = (float(v) for v in lab1)
    L2, a2, b2 = (float(v) for v in lab2)
    C1, C2 = math.hypot(a1, b1), math.hypot(a2, b2)
    Cbar = (C1 + C2) / 2.0
    G = 0.5 * (1 - math.sqrt(Cbar**7 / (Cbar**7 + 25**7))) if Cbar > 0 else 0.0
    a1p, a2p = (1 + G) * a1, (1 + G) * a2
    C1p, C2p = math.hypot(a1p, b1), math.hypot(a2p, b2)
    h1p = math.degrees(math.atan2(b1, a1p)) % 360 if (a1p or b1) else 0.0
    h2p = math.degrees(math.atan2(b2, a2p)) % 360 if (a2p or b2) else 0.0
    dLp = L2 - L1
    dCp = C2p - C1p
    if C1p * C2p == 0:
        dhp = 0.0
    elif abs(h2p - h1p) <= 180:
        dhp = h2p - h1p
    elif h2p - h1p > 180:
        dhp = h2p - h1p - 360
    else:
        dhp = h2p - h1p + 360
    dHp = 2 * math.sqrt(C1p * C2p) * math.sin(math.radians(dhp) / 2)
    Lbar = (L1 + L2) / 2
    Cbarp = (C1p + C2p) / 2
    if C1p * C2p == 0:
        hbarp = h1p + h2p
    elif abs(h1p - h2p) <= 180:
        hbarp = (h1p + h2p) / 2
    elif h1p + h2p < 360:
        hbarp = (h1p + h2p + 360) / 2
    else:
        hbarp = (h1p + h2p - 360) / 2
    T = (
        1
        - 0.17 * math.cos(math.radians(hbarp - 30))
        + 0.24 * math.cos(math.radians(2 * hbarp))
        + 0.32 * math.cos(math.radians(3 * hbarp + 6))
        - 0.20 * math.cos(math.radians(4 * hbarp - 63))
    )
    dTheta = 30 * math.exp(-(((hbarp - 275) / 25) ** 2))
    Rc = 2 * math.sqrt(Cbarp**7 / (Cbarp**7 + 25**7)) if Cbarp > 0 else 0.0
    Sl = 1 + (0.015 * (Lbar - 50) ** 2) / math.sqrt(20 + (Lbar - 50) ** 2)
    Sc = 1 + 0.045 * Cbarp
    Sh = 1 + 0.015 * Cbarp * T
    Rt = -math.sin(math.radians(2 * dTheta)) * Rc
    return math.sqrt(
        (dLp / Sl) ** 2
        + (dCp / Sc) ** 2
        + (dHp / Sh) ** 2
        + Rt * (dCp / Sc) * (dHp / Sh)
    )


def _lab(image: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB).astype(np.float32)
    lab[..., 0] *= 100.0 / 255.0
    lab[..., 1] -= 128.0
    lab[..., 2] -= 128.0
    return lab


def _snap(
    image: np.ndarray, seed: tuple[float, float], radius: float
) -> tuple[float, float]:
    """Move the seed to the most lesion-like pixel within the tap radius.

    Lesion-like is the CIELAB distance from the median colour of the ring around the
    tap: a dark scab, a red incision and a blood spot all stand out that way, and
    flat skin does not. The move is bounded by the radius, so a tap cannot jump to a
    different part of the photograph.
    """
    h, w = image.shape[:2]
    x, y = int(round(seed[0])), int(round(seed[1]))
    reach = max(6, int(round(radius * 1.5)))
    x0, x1 = max(0, x - reach), min(w, x + reach + 1)
    y0, y1 = max(0, y - reach), min(h, y + reach + 1)
    patch = _lab(image[y0:y1, x0:x1])
    local = np.zeros(patch.shape[:2], np.uint8)
    cv2.circle(local, (x - x0, y - y0), reach, 1, -1)
    ring = np.zeros(patch.shape[:2], np.uint8)
    cv2.circle(ring, (x - x0, y - y0), int(reach * 1.6) + 3, 1, -1)
    ring[local > 0] = 0
    if ring.sum() == 0 or local.sum() == 0:
        return seed
    reference = np.median(patch[ring > 0].reshape(-1, 3), axis=0)
    distance = np.linalg.norm(patch - reference.reshape(1, 1, 3), axis=2)
    distance[local == 0] = 0
    dy, dx = np.unravel_index(int(np.argmax(distance)), distance.shape)
    return float(x0 + dx), float(y0 + dy)


def _nearest_component(mask: np.ndarray, seed: tuple[int, int], radius: float) -> np.ndarray:
    """The component of ``mask`` closest to the seed, if one is close enough.

    A tap lands near the wound rather than on one particular pixel, so requiring the
    seed to be inside the component throws away good detections a few pixels away.
    """
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if count <= 1:
        return np.zeros_like(mask)
    x, y = seed
    best, best_distance = None, float("inf")
    for label in range(1, count):
        if stats[label, cv2.CC_STAT_AREA] < 16:
            continue
        ys, xs = np.nonzero(labels == label)
        if not len(xs):
            continue
        distance = float(np.min(np.hypot(xs - x, ys - y)))
        if distance < best_distance:
            best, best_distance = label, distance
    if best is None or best_distance > max(4.0, radius * 2.0):
        return np.zeros_like(mask)
    return (labels == best).astype(np.uint8)


def _contrast_region(crop: np.ndarray, seed: tuple[int, int], radius: float) -> np.ndarray:
    """Pixels near the seed that differ from the local skin, as a region.

    Used when GrabCut finds no boundary: thresholds the CIELAB distance from the
    median colour of an annulus around the seed, inside a disc of one radius.
    """
    h, w = crop.shape[:2]
    lab = _lab(crop)
    x, y = seed
    annulus = np.zeros((h, w), np.uint8)
    cv2.circle(annulus, (x, y), max(6, int(round(radius * 2.5))), 1, -1)
    inner = np.zeros((h, w), np.uint8)
    cv2.circle(inner, (x, y), max(4, int(round(radius))), 1, -1)
    annulus[inner > 0] = 0
    if annulus.sum() == 0:
        return np.zeros((h, w), np.uint8)
    reference = np.median(lab[annulus > 0].reshape(-1, 3), axis=0)
    distance = np.linalg.norm(lab - reference.reshape(1, 1, 3), axis=2)
    candidate = ((distance > 2 * MIN_SEED_DELTA_E) & (inner > 0)).astype(np.uint8)
    candidate = cv2.morphologyEx(candidate, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    count, labels = cv2.connectedComponents(candidate, connectivity=8)
    if count > 1 and candidate[y, x] > 0:
        return fill_holes((labels == labels[y, x]).astype(np.uint8))
    return np.zeros((h, w), np.uint8)


def _region_contrast(lab_crop: np.ndarray, mask: np.ndarray) -> float:
    """How far the segmented region sits from the skin immediately around it."""
    if mask.sum() == 0:
        return 0.0
    ring = cv2.dilate(mask, np.ones((21, 21), np.uint8))
    ring[mask > 0] = 0
    return _delta_e(lab_crop[mask > 0], lab_crop[ring > 0])


def _refine(crop: np.ndarray, seed_in_crop: tuple[int, int], radius: float) -> np.ndarray:
    """Seeded GrabCut inside the crop, with the seed as definite foreground."""
    h, w = crop.shape[:2]
    mask = np.full((h, w), cv2.GC_PR_BGD, np.uint8)
    r = max(3, int(round(radius * 0.5)))
    x, y = seed_in_crop
    cv2.circle(mask, (x, y), r, cv2.GC_FGD, -1)
    cv2.circle(mask, (x, y), int(round(radius * 2.0)), cv2.GC_PR_FGD, -1)
    border = max(2, int(0.02 * min(h, w)))
    mask[:border, :] = cv2.GC_BGD
    mask[-border:, :] = cv2.GC_BGD
    mask[:, :border] = cv2.GC_BGD
    mask[:, -border:] = cv2.GC_BGD
    bgd = np.zeros((1, 65), np.float64)
    fgd = np.zeros((1, 65), np.float64)
    cv2.grabCut(crop, mask, None, bgd, fgd, 4, cv2.GC_INIT_WITH_MASK)
    return np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 1, 0).astype(np.uint8)


def seeded_wound_mask(
    image: np.ndarray,
    points: tuple[tuple[float, float], ...],
    radius: float,
    config: DetectionConfig,
) -> SeededMask:
    """Find the wound boundary from one or more seed points, or refuse.

    Each seed gets its own window and its own answer; the masks are unioned, and
    the seed that produced the largest region decides the reported source.
    """
    height, width = image.shape[:2]
    lab = _lab(image)
    union = np.zeros((height, width), np.uint8)
    sources: list[str] = []
    notes: list[str] = []
    best_delta = 0.0
    best_crop = (0, 0, width, height)
    best_seed = (0.0, 0.0)
    for sx, sy in points:
        if not (0 <= sx < width and 0 <= sy < height):
            raise ImplausibleMaskError(
                f"the seed ({sx:.0f}, {sy:.0f}) is outside the {width}x{height} photograph"
            )
        # A tap is approximate, so the seed snaps to the strongest local anomaly
        # within the user's radius. On clean skin there is no such anomaly and the
        # snap stays put, which is what keeps the refusal honest.
        sx, sy = _snap(image, (sx, sy), radius)
        x0, y0, x1, y1 = _window((height, width), (sx, sy), radius)
        crop = image[y0:y1, x0:x1]
        cx, cy = int(round(sx - x0)), int(round(sy - y0))

        # The seed patch against the annulus around it: is there anything here?
        if config.mode == "trace":
            # The seeded path uses the same detector as the automatic one.
            probability = wound_probability_trace(crop, config.onnx)
        else:
            probability = _pass(crop, config.onnx)
        model_mask = fill_holes(largest_component((probability >= config.onnx.threshold).astype(np.uint8)))
        local = _nearest_component(model_mask, (cx, cy), radius)
        if local.sum() < 16:
            # The model found nothing at the seed: refine from the seed instead.
            refined = _refine(crop, (cx, cy), radius)
            count_r, labels_r = cv2.connectedComponents(refined, connectivity=8)
            if count_r > 1 and refined[cy, cx] > 0:
                refined = (labels_r == labels_r[cy, cx]).astype(np.uint8)
            else:
                refined = np.zeros_like(refined)
            refined = fill_holes(refined)
            if refined[cy, cx] > 0 and refined.sum() >= 16:
                local = refined
                sources.append("seeded-refinement")
            else:
                # Second strategy: a local contrast region. GrabCut needs a real
                # edge and collapses on a lesion a few pixels across, which is
                # exactly the case a tap exists for.
                refined = _contrast_region(crop, (cx, cy), radius)
                if refined[cy, cx] > 0 and refined.sum() >= 16:
                    local = refined
                    sources.append("seeded-refinement")
                else:
                    notes.append(
                        f"nothing at the seed ({sx:.0f}, {sy:.0f}): the model returned no "
                        "region, GrabCut found no boundary, and the local contrast "
                        "region was empty"
                    )
                    continue
        else:
            sources.append("seeded-model")

        delta = _region_contrast(lab[y0:y1, x0:x1], local)
        best_delta, best_crop, best_seed = delta, (x0, y0, x1, y1), (sx, sy)
        if delta < MIN_SEED_DELTA_E:
            notes.append(
                f"the region found at the seed ({sx:.0f}, {sy:.0f}) differs from the skin "
                f"around it by only dE00 {delta:.1f}, under the {MIN_SEED_DELTA_E:.0f} "
                "needed to call it a wound"
            )
            continue
        if local.sum() > 0.9 * local.size:
            notes.append(
                f"the mask from the seed at ({sx:.0f}, {sy:.0f}) fills "
                f"{local.mean():.0%} of the window, which is skin rather than a wound"
            )
            continue
        union[y0:y1, x0:x1] = np.maximum(union[y0:y1, x0:x1], local)

    if union.sum() == 0:
        raise NoWoundFoundError(
            "nothing to place on: " + ("; ".join(notes) if notes else "no seed produced a mask")
        )
    mask = fill_holes(largest_component(union))
    if mask.sum() > 0.25 * mask.size:
        raise ImplausibleMaskError(
            f"the seeded mask covers {mask.mean():.0%} of the frame, which is a limb or "
            "background rather than a wound"
        )
    source = "seeded-model" if "seeded-model" in sources else "seeded-refinement"
    return SeededMask(
        mask=mask,
        source=source,
        crop=best_crop,
        seed=best_seed,
        delta_e=best_delta,
        note="; ".join(notes),
    )


def detect_wound_seeded(
    image: np.ndarray,
    points: tuple[tuple[float, float], ...],
    radius: float,
    config: DetectionConfig,
    gates: GateConfig,
) -> Detection:
    """A :class:`Detection` from the seeded path, carrying the same downstream fields."""
    r = radius if radius > 0 else 0.015 * min(image.shape[:2])
    seeded = seeded_wound_mask(image, points, r, config)
    mask = seeded.mask
    # A tap on a lesion a few pixels across produces a box the refinement cannot
    # work in, so the mask is grown to a workable minimum. That is a few pixels of
    # room, not a guess at the wound's true size.
    ys, xs = np.nonzero(mask)
    if len(xs):
        small = min(int(xs.max() - xs.min()), int(ys.max() - ys.min()))
        if small < 12:
            grow = int(np.ceil((12 - small) / 2)) + 1
            mask = cv2.dilate(mask, np.ones((2 * grow + 1, 2 * grow + 1), np.uint8))
    ys, xs = np.nonzero(mask)
    box = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
    skin = skin_mask(image, config)
    fraction = float((skin > 0).mean())
    if fraction < 0.15:
        limb = np.full(image.shape[:2], 255, np.uint8)
        width = float(min(image.shape[:2]))
    else:
        limb, width = skin, arm_width_px(skin)
    return Detection(
        box=box,
        coarse_mask=mask * 255,
        score=mask.astype(np.float32),
        source=seeded.source,
        arm_width_px=width,
        limb_mask=limb,
    )
