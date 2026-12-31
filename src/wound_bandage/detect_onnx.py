"""Pretrained wound segmentation: the only detector the pipeline ships with.

The classical colour detector in :mod:`wound_bandage.detect_color` asked "which
part of this photo is redder or darker than the skin around it". On a random
sample of real photographs that question has almost no discriminative power: it
fires on 78% of wound photographs and 84% of healthy feet, because a shadow, a
crease, a nail bed and a toe are all redder than the skin around them. It is kept
behind ``--detector color`` as a demonstration, and the README says what it is
worth.

This module runs a small U-Net (ResNet18 encoder, 320x320 input, ONNX, CPU)
trained for binary wound segmentation and hands its mask to the same downstream
pipeline as before: minimum-area rectangle, millimetre sizing from the limb's
width, material, blending, metrics.

Four things it is deliberate about:

* **the weights are not in this repository.** They are downloaded on first use,
  checked against a pinned SHA-256 and byte size, and cached. A missing runtime, a
  failed download or a hash mismatch raises :class:`ModelUnavailableError`, which
  the CLI turns into one line and a non-zero exit. There is no fallback: a
  detector that quietly becomes a different detector is worse than a refusal;
* **the model's licence and the provenance of its training data are recorded**
  in :data:`MODEL`, in the README and in ``samples/licensed/LICENCES.md``;
* **the mask is asserted, not negotiated.** An empty mask, an implausible area, a
  mask that runs into the frame edge or a mask that is really several separate
  regions all stop the run with the reason. Nothing is placed on a mask that only
  half passed;
* **the model runs at its own scale.** It was trained on 320x320 clinical
  photographs; a 4000px phone photo of an arm downscaled to one 320 pass puts a
  1 cm wound at two or three pixels. So the frame is run once whole and once in
  four overlapping half-frame crops, and the two probability maps are combined by
  maximum. That is a resolution fix, not a threshold, and its measured effect on
  both the wound and the healthy samples is in the report.
"""

from __future__ import annotations

import hashlib
import os
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .config import DetectionConfig, GateConfig, OnnxConfig
from .detect_color import Diagnosis, Detection, arm_width_px, skin_mask
from .errors import ImplausibleMaskError, ModelUnavailableError
from .gates import GateResult
from .mask import fill_holes, largest_component


@dataclass(frozen=True)
class ModelSpec:
    """One ONNX artifact: where it comes from, what it should hash to, its licence."""

    name: str
    filename: str
    url: str
    sha256: str
    size_bytes: int
    input_size: int
    licence: str
    source: str
    provenance: str


# WoundVision AI, V6 stage 1 (binary wound detector). The model card declares
# ``license: mit`` for the repository, which covers these exported weights.
# Provenance, recorded because a permissive weight licence does not say where the
# pixels came from: the V6 stage-1 training set mixes LUTSeg (CC BY 4.0), the FUSeg
# 2021 and DFUC 2022 cohorts (published for research / non-commercial use) and a
# healthy-skin negative set (Apache 2.0). The same repository ships
# ``woundvision_v5_augmented.onnx``, described as trained on CC BY 4.0 data only: a
# heavier ResNet34 that measured worse on this project's test set, kept as the
# clean-provenance alternative rather than the default.
MODEL = ModelSpec(
    name="WoundVision V6 stage 1 (U-Net ResNet18, binary wound)",
    filename="woundvision_v6_stage1_wound.onnx",
    url=(
        "https://huggingface.co/salmanid/woundvision-ai/resolve/main/"
        "woundvision_v6_stage1_wound.onnx"
    ),
    sha256="e4f80670907a62e6fec67802483090e4c9b9a9e6f5996c993239d0fe6de9af09",
    size_bytes=57317798,
    input_size=320,
    licence="MIT (model card, huggingface.co/salmanid/woundvision-ai)",
    source="https://huggingface.co/salmanid/woundvision-ai",
    provenance=(
        "trained on LUTSeg (CC BY 4.0), FUSeg 2021 and DFUC 2022 cohorts "
        "(published for research / non-commercial use) and a healthy-skin negative "
        "set (Apache 2.0); see samples/licensed/LICENCES.md"
    ),
)

# ImageNet statistics: the encoder is a torchvision ResNet18, so the model expects
# RGB in [0, 1] normalised by these. Feeding raw [0, 1] produces an all-zero mask,
# which is how this was established rather than assumed.
_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
_STD = np.array([0.229, 0.224, 0.225], np.float32)

_SESSIONS: dict[str, object] = {}


def default_model_dir() -> Path:
    """Where the weights live: ``BANDAGE_MODEL_DIR`` or the user's cache."""
    override = os.environ.get("BANDAGE_MODEL_DIR")
    if override:
        return Path(override).expanduser()
    cache = os.environ.get("XDG_CACHE_HOME")
    base = Path(cache).expanduser() if cache else Path.home() / ".cache"
    return base / "wound_bandage" / "models"


def weights_path(config: OnnxConfig, spec: ModelSpec | None = None) -> Path:
    spec = spec or MODEL
    directory = (
        Path(config.model_dir).expanduser() if config.model_dir else default_model_dir()
    )
    return directory / spec.filename


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_weights(path: Path, spec: ModelSpec | None = None) -> None:
    """Raise unless the file on disk is the pinned artifact, byte for byte."""
    spec = spec or MODEL
    if not path.exists():
        raise ModelUnavailableError(
            f"the segmentation weights are not at {path}; run once with network "
            f"access to download them, or fetch them by hand with "
            f"`curl -L -o {path} {spec.url}`"
        )
    size = path.stat().st_size
    if size != spec.size_bytes:
        raise ModelUnavailableError(
            f"{path} is {size} bytes, expected {spec.size_bytes}; delete it and "
            "rerun to download the pinned weights again"
        )
    digest = _sha256(path)
    if digest != spec.sha256:
        raise ModelUnavailableError(
            f"{path} hashes to {digest[:16]}..., expected {spec.sha256[:16]}...; "
            "delete it and rerun to download the pinned weights again"
        )


def ensure_weights(config: OnnxConfig, spec: ModelSpec | None = None) -> Path:
    """Path to the pinned weights, downloading them once if they are missing.

    The download goes to a temporary file and is renamed only after the size and
    the SHA-256 match, so an interrupted download cannot leave a half-file that
    later looks valid.
    """
    spec = spec or MODEL
    path = weights_path(config, spec)
    if path.exists():
        verify_weights(path, spec)
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(path.suffix + ".part")
    url = config.model_url or spec.url
    try:
        with urllib.request.urlopen(url, timeout=config.download_timeout) as response:
            with partial.open("wb") as handle:
                while True:
                    chunk = response.read(1 << 20)
                    if not chunk:
                        break
                    handle.write(chunk)
    except (urllib.error.URLError, OSError, TimeoutError) as error:
        partial.unlink(missing_ok=True)
        raise ModelUnavailableError(
            f"could not download the segmentation weights from {url}: {error}. "
            f"Fetch them once by hand with `curl -L -o {path} {url}` and rerun"
        ) from error
    try:
        verify_weights(partial, spec)
    except ModelUnavailableError:
        partial.unlink(missing_ok=True)
        raise
    partial.replace(path)
    return path


def _session(config: OnnxConfig, spec: ModelSpec | None = None):
    """One ONNX Runtime session per weight file, reused across images."""
    path = ensure_weights(config, spec)
    key = str(path)
    if key not in _SESSIONS:
        try:
            import onnxruntime as ort  # noqa: PLC0415 - optional dependency
        except ImportError as error:  # pragma: no cover - depends on the environment
            raise ModelUnavailableError(
                "onnxruntime is not installed; `pip install onnxruntime` (pinned in "
                "requirements.txt)"
            ) from error
        options = ort.SessionOptions()
        low_mem = os.environ.get("BANDAGE_LOW_MEMORY") == "1"
        options.intra_op_num_threads = 1 if low_mem else config.threads
        if low_mem:
            options.enable_cpu_mem_arena = False
            options.enable_mem_pattern = False
        options.log_severity_level = 3
        _SESSIONS[key] = ort.InferenceSession(
            str(path), sess_options=options, providers=["CPUExecutionProvider"]
        )
    return _SESSIONS[key]


def session_for(config: OnnxConfig, spec: ModelSpec | None = None):
    """Public name for the cached session, used by the WoundTrace detector."""
    return _session(config, spec)


def clear_session_cache() -> None:
    """Drop cached sessions, so a test can point at a different weight file."""
    _SESSIONS.clear()


def _prepare(image: np.ndarray, size: int) -> np.ndarray:
    """BGR uint8 in, the model's NCHW float input out.

    The frame is stretched to the model's square input and the probability map is
    stretched back, so the mapping between the two is exact and needs no letterbox
    arithmetic.
    """
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    resized = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA)
    normalised = (resized - _MEAN) / _STD
    return normalised.transpose(2, 0, 1)[None].astype(np.float32)


def _pass(image: np.ndarray, config: OnnxConfig) -> np.ndarray:
    """One forward pass, returned as a probability map at the crop's resolution."""
    session = _session(config)
    size = int(MODEL.input_size)
    name = session.get_inputs()[0].name
    output = session.run(None, {name: _prepare(image, size)})[0]
    if output.ndim != 4:
        raise ModelUnavailableError(f"unexpected model output shape {output.shape}")
    if output.shape[1] == 1:
        probability = 1.0 / (1.0 + np.exp(-output[0, 0]))
    else:
        # A multi-class tissue head: the wound is everything that is not background.
        shifted = output[0] - output[0].max(axis=0)
        exp = np.exp(shifted)
        probability = 1.0 - (exp / exp.sum(axis=0))[0]
    return cv2.resize(
        probability.astype(np.float32),
        (image.shape[1], image.shape[0]),
        interpolation=cv2.INTER_LINEAR,
    )


def wound_probability(image: np.ndarray, config: OnnxConfig) -> np.ndarray:
    """Per-pixel wound probability at the image's own resolution.

    Coarse-to-fine: the whole frame, then the four overlapping half-frame crops,
    combined by maximum. A wound that occupies a few pixels of the whole-frame pass
    occupies twenty in a half-frame crop, which is the scale the model was trained
    at. ``config.coarse_to_fine`` false means the whole-frame pass only.
    """
    whole = _pass(image, config)
    if not config.coarse_to_fine:
        return whole
    # A photograph already at the model's own scale gains nothing from a second
    # pass: the fine crops would be upsampled, which invents detail rather than
    # recovering it. 1.6x is where the whole-frame pass starts costing more than a
    # pixel of a 1 cm wound.
    if max(image.shape[:2]) <= int(1.6 * MODEL.input_size):
        return whole
    height, width = image.shape[:2]
    combined = whole.copy()
    half_h, half_w = height // 2, width // 2
    for y0 in (0, half_h):
        for x0 in (0, half_w):
            crop = image[
                y0 : y0 + half_h + half_h // 2,
                x0 : x0 + half_w + half_w // 2,
            ]
            if crop.shape[0] < 16 or crop.shape[1] < 16:
                continue
            local = _pass(crop, config)
            region = combined[
                y0 : y0 + local.shape[0], x0 : x0 + local.shape[1]
            ]
            np.maximum(region, local, out=region)
    return combined


def _limb_reference(
    image: np.ndarray, config: DetectionConfig
) -> tuple[np.ndarray, float]:
    """The limb mask and its width, for the millimetre sizing.

    The mask is the same YCrCb skin band the colour detector used. It is no longer
    needed to find the wound, only to measure the limb and to keep the dressing on
    it, so a photo where the band fails now costs a sizing estimate instead of a
    false detection.
    """
    skin = skin_mask(image, config)
    fraction = float((skin > 0).mean())
    if fraction < 0.15:
        # The band did not recognise this skin tone or this light. Fall back to the
        # frame as the limb: the dressing keeps its frame-fit clamp but is not
        # constrained to a mask we do not trust.
        return (
            np.full(image.shape[:2], 255, np.uint8),
            float(min(image.shape[:2])),
            fraction,
        )
    return skin, arm_width_px(skin), fraction


def assert_plausible(mask: np.ndarray, gates: GateConfig) -> None:
    """Fail loudly on a mask that cannot be a single wound inside this frame.

    These are assertions about the shape of an answer, not tuned colour
    thresholds: an empty mask, an area outside the plausible range, a mask running
    into the frame edge, and a mask that is really several separate regions. The
    area limits are the ones the pipeline already used (0.15% to 15% of the frame),
    and the frame-edge rule is the one the old gates applied.
    """
    binary = (mask > 0).astype(np.uint8)
    pixels = int(binary.sum())
    height, width = binary.shape[:2]
    total = float(height * width)
    if pixels == 0:
        raise ImplausibleMaskError(
            "the segmentation model marked nothing: no wound in this photo, or a "
            "wound it was not trained on"
        )
    if pixels < gates.min_absolute_area_px:
        raise ImplausibleMaskError(
            f"the segmentation model marked {pixels}px, under the "
            f"{gates.min_absolute_area_px}px minimum: that is noise, not a wound"
        )
    area_fraction = pixels / total
    if area_fraction < gates.min_area_fraction:
        raise ImplausibleMaskError(
            f"the segmentation model marked {area_fraction:.2%} of the frame, under "
            f"the {gates.min_area_fraction:.2%} floor"
        )
    if area_fraction > gates.max_area_fraction:
        raise ImplausibleMaskError(
            f"the segmentation model marked {area_fraction:.0%} of the frame, above "
            f"the {gates.max_area_fraction:.0%} ceiling: that is a whole limb or "
            "background, not a wound"
        )
    ys, xs = np.nonzero(binary)
    if (
        xs.min() < gates.border_px
        or ys.min() < gates.border_px
        or xs.max() >= width - gates.border_px
        or ys.max() >= height - gates.border_px
    ):
        raise ImplausibleMaskError(
            "the segmentation model's mask runs into the frame edge, so the wound is "
            "cut off by the crop and its size and centre cannot be trusted; retake "
            "the photo with the whole wound inside the frame"
        )
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if count > 2:
        largest = int(stats[1:, cv2.CC_STAT_AREA].max())
        if largest < 0.75 * pixels:
            raise ImplausibleMaskError(
                f"the segmentation model marked {count - 1} separate regions and the "
                f"largest holds only {largest / pixels:.0%} of the marked area, so it "
                "is not describing one wound"
            )


def _mask_from_probability(probability: np.ndarray, threshold: float) -> np.ndarray:
    binary = (probability >= threshold).astype(np.uint8)
    return fill_holes(largest_component(binary))


def detect_wound_onnx(
    image: np.ndarray,
    config: DetectionConfig,
    gates: GateConfig,
) -> Detection:
    """Segment the wound with the pretrained model, or raise with the reason."""
    probability = wound_probability(image, config.onnx)
    mask = _mask_from_probability(probability, config.onnx.threshold)
    assert_plausible(mask, gates)
    ys, xs = np.nonzero(mask)
    box = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
    limb, width, _ = _limb_reference(image, config)
    return Detection(
        box=box,
        coarse_mask=mask * 255,
        score=probability,
        source="onnx:woundvision-v6-stage1",
        arm_width_px=width,
        limb_mask=limb,
    )


def diagnose_wound_onnx(
    image: np.ndarray,
    config: DetectionConfig,
    gates: GateConfig,
) -> Diagnosis:
    """The same segmentation, reported as a diagnosis instead of raised.

    The licensed report needs to say whether the model fired and, when it did not,
    which assertion stopped it.
    """
    probability = wound_probability(image, config.onnx)
    mask = _mask_from_probability(probability, config.onnx.threshold)
    _, _, skin_fraction = _limb_reference(image, config)
    pixels = int(mask.sum())
    area_fraction = pixels / float(image.shape[0] * image.shape[1])
    try:
        assert_plausible(mask, gates)
    except ImplausibleMaskError as error:
        verdict = GateResult(
            passed=False,
            area_fraction=area_fraction,
            red_excess=float("nan"),
            solidity=1.0,
            skin_border_overlap=0.0,
            touches_frame="frame edge" in str(error),
            reason=str(error),
        )
        return Diagnosis(
            skin_fraction=skin_fraction,
            threshold=config.onnx.threshold,
            candidate_count=1 if pixels else 0,
            best=verdict,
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
