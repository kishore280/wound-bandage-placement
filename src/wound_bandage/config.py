"""Tunable settings.

Everything the pipeline does that has a number attached lives here, so a run can
be reproduced from a config alone and the CLI stays a thin parser.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

# Below this the short side of a photo cannot hold a readable dressing.
MIN_IMAGE_SIDE = 64


@dataclass(frozen=True)
class OnnxConfig:
    """The pretrained segmentation model that is now the default detector.

    The weights are not part of this repository: they are downloaded on first use
    and checked against a pinned SHA-256 and byte size (see
    :mod:`wound_bandage.detect_onnx`). Nothing here is tuned to the test set: the
    threshold is 0.5 on the model's own sigmoid output and the input is the
    model's native square size.
    """

    # Where the weights live. Empty means BANDAGE_MODEL_DIR, else the user's cache
    # directory (~/.cache/wound_bandage/models).
    model_dir: str = ""
    # Override the download URL only to point at a mirror or a local file:// copy.
    model_url: str = ""
    threshold: float = 0.5
    # Coarse-to-fine: after the whole frame, run four overlapping half-frame crops
    # and combine by maximum. The model works at 320px, so on a phone photo the
    # whole-frame pass puts a small wound at two or three pixels; a half-frame crop
    # brings it back to the scale the model was trained at.
    coarse_to_fine: bool = True
    # WoundTrace only: snap the model's outline to the colour edge with GrabCut,
    # seeded by the probability map. Off by default because it did not reproduce
    # their 0.800 to 0.819 Dice here: on this project's photographs it changed no
    # outcome on the licensed set and flipped two borderline web photos in opposite
    # directions. --refine turns it on; the numbers are in the README.
    refine: bool = False
    download_timeout: float = 120.0
    # ONNX Runtime CPU threads. 0 lets the runtime decide.
    threads: int = 0


@dataclass(frozen=True)
class DetectionConfig:
    """How the wound is found.

    ``mode="trace"`` is the default: WoundTrace, the segmenter trained on
    smartphone and clinical wound photographs with healthy skin as explicit
    negatives (:mod:`wound_bandage.detect_trace`). ``mode="onnx"`` is the previous
    model, WoundVision V6, kept because the README's before-and-after numbers are
    measured against it. ``mode="color"`` is the classical detector, a
    demonstration and not fit for use.
    """

    mode: str = "trace"
    # A pixel counts as skin when its YCrCb chroma sits in this band. The band is
    # deliberately wide: it has to hold light and dark skin under mixed light.
    # Wide on purpose: a warm indoor light pushes skin to Cr 180+ and Cb below
    # 80, and a narrower band loses the arm entirely on such a photo.
    skin_cr: tuple[int, int] = (133, 200)
    skin_cb: tuple[int, int] = (65, 135)
    min_skin_fraction: float = 0.04
    # Wound score = local a* excess plus a weighted local L* drop, both in CIELAB
    # units, so it is relative to the arm's own neighbourhood rather than absolute.
    darkness_weight: float = 0.55
    threshold_sigma: float = 2.6
    min_score: float = 4.0
    # The local background is taken with a morphological opening/closing whose
    # structuring element is this fraction of the short side. Large enough to
    # span a wound, small enough that the limb's shading is not treated as one.
    structure_scale: float = 0.09
    min_structure_px: int = 31
    max_structure_px: int = 151
    # Candidates are only considered within this many pixels of real skin. A wound
    # is surrounded by skin, so a ring of it plus hole filling recovers the inside
    # of a very red wound without letting red background objects through.
    skin_dilate_px: int = 9
    # The pretrained segmentation model (default path).
    onnx: OnnxConfig = field(default_factory=OnnxConfig)
    # Seeded mode: one or more points on the wound, in image pixels, and an optional
    # radius estimate. Empty means automatic detection, which is the default. With a
    # seed the boundary is found in a crop around it (see wound_bandage.seed).
    seed_points: tuple[tuple[float, float], ...] = ()
    seed_radius_px: float = 0.0


@dataclass(frozen=True)
class GateConfig:
    """Plausibility limits a candidate has to pass before anything is placed."""

    # A 1 cm laceration on a full-frame arm photo is well under 0.5% of the
    # frame, so the floor is 0.15% plus an absolute pixel minimum instead.
    min_area_fraction: float = 0.0015
    min_absolute_area_px: int = 300
    max_area_fraction: float = 0.15
    min_red_excess: float = 2.5
    min_solidity: float = 0.35
    max_skin_border_overlap: float = 0.50
    border_px: int = 2
    ring_width_px: int = 12
    # A wound is inside the photograph, not cut off by its edge.
    reject_frame_touch: bool = True


@dataclass(frozen=True)
class MaskConfig:
    """How the detected region is turned into a clean binary mask."""

    box_growth: float = 0.18
    grabcut_iterations: int = 4
    open_kernel: int = 5
    close_kernel: int = 9


@dataclass(frozen=True)
class PlacementConfig:
    """How the band-aid is sized, oriented and fitted to the frame."""

    # A standard adhesive strip is 72 x 19 mm. Sizes are derived in millimetres
    # from an assumed limb width, then clamped so the strip always covers the wound.
    strip_length_mm: float = 72.0
    strip_width_mm: float = 19.0
    assumed_limb_width_mm: float = 80.0
    min_cover_factor: float = 1.35
    max_cover_factor: float = 2.20
    min_width_factor: float = 1.25
    min_length_px: int = 40
    max_image_fraction: float = 0.70
    taper: float = 0.08
    rotation_offset_deg: float = 0.0
    margin_px: int = 6


@dataclass(frozen=True)
class RenderConfig:
    """Appearance of the synthetic band-aid before it is warped onto the arm."""

    pad_length_fraction: float = 0.38
    pad_width_fraction: float = 0.70
    adhesive_color: tuple[float, float, float] = (0.89, 0.81, 0.68)
    pad_color: tuple[float, float, float] = (0.93, 0.89, 0.79)
    border_color: tuple[float, float, float] = (0.72, 0.60, 0.44)
    adhesive_alpha: float = 0.50
    supersample: int = 4
    # Weave and perforation sizes are given in output pixels and converted to
    # sprite pixels inside the renderer, so the fibre detail is the same physical
    # size on the arm whatever the strip's size is. A 19 mm strip is about 260 px
    # wide at the demo's output size, so 1 mm is roughly 14 px and a 0.5 mm thread
    # pitch lands near 6-7 px: the strongest frequency the eye has, which is why
    # the pad has to carry real fibre detail at 1:1.
    # Gauze, not knit: 0.75 mm between thread centres is what the reference
    # dressing in samples/forearm_laceration.jpg measures at 1:1. The pitch is
    # physical and converted through the strip's own width, so the mesh stays the
    # same size on the arm at any output scale.
    weave_pitch_mm: float = 0.85
    # Fraction of each cell the thread covers; the rest is the aperture.
    weave_duty: float = 0.55
    # How dark a hole reads. A hole looks into the pad, so it is much darker than
    # the thread, and that contrast is most of what makes gauze look like gauze.
    aperture_darkness: float = 0.52
    strip_width_mm: float = 19.0
    perforation_spacing_px: float = 14.0


@dataclass(frozen=True)
class BlendConfig:
    """How the warped band-aid is made to sit on the skin.

    The order the fields appear in is the order the stages run: black level,
    colour and light match, shadow, grain, edge.
    """

    match_black_level: bool = True
    match_chroma: bool = True
    # How far the patch's chroma is pulled toward the arm's. Full transfer would
    # tint a white pad with skin, which looks like a skin-coloured sticker.
    chroma_strength: float = 0.72
    luminance_clamp: tuple[float, float] = (0.60, 1.40)
    shading_strength: float = 0.75
    contact_opacity: float = 0.26
    cast_opacity: float = 0.34
    ambient_opacity: float = 0.07
    cast_offset: float = 0.08
    add_grain: bool = True
    # The photo is never as sharp as a freshly drawn sprite; softening the patch
    # by about a pixel is the difference between "in the photo" and "on the photo".
    soften_sigma: float = 0.6
    feather_erode_px: int = 3
    feather_blur_sigma: float = 3.2
    # Shadow under the lifted corner, on top of the three usual passes.
    lift_opacity: float = 0.55
    # Grain is a tile taken from flat skin, not white noise, so it carries the
    # sensor's own correlation; its amplitude follows a luminance curve.
    grain_tile_px: int = 64
    seamless_clone: bool = False
    clone_weight: float = 0.35


@dataclass(frozen=True)
class Settings:
    """Every setting the pipeline reads."""

    detection: DetectionConfig = field(default_factory=DetectionConfig)
    gates: GateConfig = field(default_factory=GateConfig)
    mask: MaskConfig = field(default_factory=MaskConfig)
    placement: PlacementConfig = field(default_factory=PlacementConfig)
    render: RenderConfig = field(default_factory=RenderConfig)
    blend: BlendConfig = field(default_factory=BlendConfig)
    # Long side of the images written to disk. Large phone photos are downscaled
    # so the demo runs in seconds; the geometry is scale invariant.
    output_long_side: int = 1400
    # Realism numbers are measured at the photograph's own pixel scale, because
    # 1:1 is where a composite is judged and where the seam metrics mean
    # something. 0 disables the native pass and reports display-scale numbers.
    native_metrics: bool = False

    def with_overrides(self, **sections: object) -> "Settings":
        """Return a copy with whole config sections replaced."""
        return replace(self, **sections)
