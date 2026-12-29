# Wound band-aid placement

Takes a photograph of an arm with a wound, finds the wound, places a band-aid on
it so it looks placed rather than pasted, and writes the original and the result
side by side.

```bash
python -m pip install -r requirements.txt
bandage demo
```

`bandage demo` runs every photo in `samples/`, writes a labelled side-by-side
image per photo, and builds the variance report:

```
outputs/forearm_abrasion/compare.png     original | band-aid placed
outputs/forearm_abrasion/result.png      the placed image alone
outputs/forearm_abrasion/mask.png        detected wound and the dressing footprint
outputs/forearm_abrasion/crop.png        the dressing at 1:1, for judging detail
outputs/forearm_abrasion/metrics.json    geometry and coverage numbers
outputs/forearm_abrasion/variants.png    the variance grid for that photo
outputs/report.md                        the variance report
```

One photo at a time:

```bash
bandage place --image samples/forearm_scratch.jpg --out outputs
```

Every table in this README comes from one of these commands, run on a clone with
the weights cached:

```bash
bandage demo                          # the drawn arm, the variance report, outputs/report.md
bandage web                           # the 27 casual web photos, outputs/web_report.md
bandage licensed --compare-color      # the licensed set, outputs/licensed_report.md
bandage place --image samples/web/w06_finger_blood.jpg --out outputs --point 1092,407
```

`bandage web` reads the hand labels in `samples/web/labels.json`, and the pixels
are in the repo, so that table reproduces exactly. The licensed random-sample rows
(80 of 120 fired on wound photos, 0 of 120 on healthy feet) are measured on 120
images each drawn with seed 0 from the Mendeley deposit `hsj38fwnvr` v3, which is
143 MB and not in the repo: those rows need the dataset downloaded, and the command
is in `samples/licensed/LICENCES.md`.

## The detector

One detector: a pretrained wound-segmentation model, run on CPU through ONNX
Runtime. It is **WoundTrace** (github.com/woooj02/woundtrace), an LR-ASPP network
on a MobileNetV3-Large backbone, 512x512 input, one output channel, 12.9 MB,
trained on FUSeg 2021, the smartphone-wound cohort CO2Wounds-V2, 1,242
healthy-feet photographs as explicit no-wound negatives, and 500 synthetic
photographs. The repository is MIT; **the weights are non-commercial**, because
part of that training data is CC BY-NC. Both facts are recorded in
`samples/licensed/LICENCES.md`.

```bash
python -m pip install -r requirements.txt   # numpy, OpenCV, onnxruntime
bandage demo                                 # first run downloads 13 MB of weights
```

The input pipeline is theirs, not a guess: the photo is letterboxed to 512 with
its aspect ratio preserved on a black square, RGB-swapped, scaled by 1/255 and
normalised with the ImageNet mean and standard deviation, the logit is clipped at
plus or minus 30 and passed through a sigmoid, and the probability map is resized
back to the photo and thresholded at 0.5. A stretch to a square would change the
wound's shape, which is the thing being segmented, so it is a letterbox.

Their GrabCut contour snap is implemented and **on by default** (`--no-refine`
turns it off). It is what keeps the darkest clean hand in the web set from being
dressed: 0.45% of the frame without the snap, 0.13% with it, under the 0.15% floor.
It also changes two licensed photographs the other way, so the swap is a trade and
both settings are in the tables below. Their reported gain of 0.019 Dice did not
reproduce here.

The previous model, WoundVision V6 stage 1 (U-Net, ResNet18, 320x320), stays
reachable as `--detector onnx`, because every before-and-after number below is
measured against it.

The weights are **not** in this repository. They are fetched once into
`~/.cache/wound_bandage/models` (or `BANDAGE_MODEL_DIR`) from a pinned commit
(`a5726a2`) and checked against a pinned SHA-256 and byte size before use; a failed download, a missing runtime or a
hash mismatch stops the run with one line saying which. There is no fallback: a
detector that quietly becomes a different detector is worse than a refusal. The
licence and the provenance of the training data are recorded in
`samples/licensed/LICENCES.md`.

Why this and not colour thresholds: the classical detector this project started
with asked "what here is redder or darker than the skin around it", which on a
random sample of real photographs fires on 78% of wound photographs and 84% of
healthy feet. It is still in the tree behind `--detector color` as a
demonstration, and the table below says what it is worth, but it is not a path
anyone should use.

## Seeded mode, when automatic detection is not enough

```bash
bandage place --image photo.jpg --out outputs --point 640,480 --radius 40
```

`--point X,Y` (repeatable) and `--radius` skip detection: the caller taps the wound
and the pipeline finds its boundary in a crop around the tap. The tap is snapped to
the strongest local anomaly within the radius, so an approximate tap works and a tap
on flat skin stays where it is. The mask then comes from the segmentation model if it
fires inside that crop (`seeded-model`), and otherwise from a seeded refinement
(`seeded-refinement`: GrabCut, then a local contrast region when GrabCut finds no
edge). Either way the region has to differ from the skin around it by at least 8
CIEDE2000 units, which is what makes a tap on clean skin refuse instead of dressing
it. `metrics.json` and the console line say which of the three happened.

Why it exists: on casual photographs of small wounds the model marks nothing at
all, and the four photographs it misses in the web set peak at 0.05 to 0.20
probability even on a native-resolution crop centred on the wound, so no tiling or
threshold change recovers them.

Measured on the four automatic misses, tap at the default radius (3% of the short
side), detector `trace`:

| photo | automatic | with a tap | path | coverage index | wound exposed |
|---|---|---|---|---|---|
| `w06_finger_blood.jpg` | refused (empty mask) | placed | seeded-model | 2.32 | 0.0% |
| `w04_palm_burn.jpg` | refused (empty mask) | placed | seeded-refinement | 2.19 | 0.0% |
| `w03_hand_stitches.jpg` | refused (empty mask) | placed | seeded-refinement | 1.91 | 0.0% |
| `w09_finger_tissue.jpg` | refused (empty mask) | placed | seeded-refinement | 1.54 | 0.0% |

Three taps on clean skin (`c02_palm_clean`, `c01_hand_dark`, `c05_arm_skin`) all
refuse. A coverage index above 1 means the 72 by 19 mm strip is larger than the
lesion, which is the sizing limit described under Limits, not a mask error.

## How it works

**Detect.** The frame is run through the segmentation model twice: once whole and
once in four overlapping half-frame crops, combined by maximum. The second pass
exists because the model works at 320x320 and was trained on clinical photographs
of that size, while a phone photo of an arm is 4000px, so a 1 cm wound lands on
two or three pixels in a single whole-frame pass. A photograph already at the
model's own scale skips the fine pass, because upsampling invents detail rather
than recovering it. The mask is the model's output thresholded at 0.5, with its
largest connected region kept and holes filled.

**Assert.** The mask has to be a plausible single wound inside the frame, and if it
is not, the run stops with the reason instead of placing something approximate: an
empty mask (no wound, or one the model was not trained on), an area under 0.15% or
over 15% of the frame, a mask running into the frame edge (the wound is cut off by
the crop, so its size and centre cannot be trusted), or several separate regions
where the largest holds under three quarters of the marked area. These are
assertions about the shape of an answer, not thresholds fitted to a test set.

**Refine.** GrabCut inside the detected box grown by 18%, seeded with the
candidate mask, then open, close, largest blob, fill holes. The seed is taken
from the detection, not from the box centre, because the centre of a curved wound
can fall outside it.

**Measure.** The mask becomes a minimum-area rectangle: centre, long side, short
side, angle. That is the whole geometry the placement needs.

**Size.** A standard adhesive strip is 72 by 19 mm. The photo carries no scale, so
the limb's own width is the ruler: an assumed 80 mm across gives millimetres per
pixel, and the strip is sized in millimetres from that, then clamped so it always
covers the wound with a margin and never grows past a plausible dressing.

**Draw.** The band-aid is drawn, not resampled from a stock photo: a pill-shaped
adhesive film with a woven pad, perforations and form shading across the width.
Drawing it means the size follows the wound and the alpha channel is exact.

**Material.** A flat fill is what makes a composite read as a sticker at 1:1, so
the pad is built from a fibre field rather than a colour: sparse Gabor
convolution (the documented fallback when no photographed specimen is
available) gives the warp and weft two different orientations at a 4.2px pitch,
a second octave adds the fibres inside the thread, and the field becomes a height
map whose normals are lit with Lambert plus a weak specular. The light direction
is measured from the arm's own shading, not assumed, and is rotated into the
strip's frame, so the sheen and the folds agree with the photograph. The weave
fades out once its pitch falls under about two output pixels, where it would
alias into moire instead of reading as fabric. Perforations are geometry: a dark
rim, a bright inner wall on the light side and a soft core, drawn at the
supersampled scale.

**Folds.** The strip carries two analytic folds (a buckle across it near one end
and a shorter one in the opposite wing) and a lifted corner at the tip. The folds
are a height field: a bump on the side the material has risen to and a valley at
the root, with different widths on the two sides, because a symmetric fold reads
as a smudge. Shading comes from the height's normals plus an explicit pass: a
narrow dark core with its highlight displaced toward the light, both tapering
out at the ends. The lifted corner is a mask, so its shadow is thrown onto the
skin by the light pass rather than painted into the sprite.

**Warp.** The sprite is perspective-warped onto the placement quad with the far
edge narrowed by 8%, so the dressing follows a curved limb instead of lying flat.
The taper narrows the far edge only; pulling its corners toward the centre would
also shorten the strip and clip the ends of a long wound.

**Blend**, in this order, which is most of the quality:

1. black level, so the patch's darkest tone matches the plate's;
2. colour and light: Reinhard mean/std transfer on a\* and b\* only, at 72%
   strength, then a clamped ratio of the arm's low-frequency luminance. The ratio
   is taken against the patch's own mean rather than the arm's absolute
   brightness, because a dressing is brighter than skin and matching absolute
   luminance would turn a white pad into a skin-coloured patch;
3. shadow, as three passes: a tight contact shadow, a cast shadow that fades with
   distance, and a wide ambient pass, tinted with the darkest colour actually
   present around the patch, plus a fourth tight pass under the lifted corner;
4. grain, taken as a tile from the flattest patch of skin in the plate (so it
   carries the sensor's own correlation rather than being white noise) and
   applied last, with an amplitude that follows a luminance curve fitted from
   three bands of the ring;
5. edge: the alpha is eroded and blurred, and the semi-transparent rim is filled
   with the patch's own colour first. A rim that mixes patch and arm colour
   carries the arm into the edge and shows up as a bright halo.

A Poisson blend is implemented and off by default (`--poisson`). An opaque fabric
patch has no gradient worth preserving, and a tight Poisson mask ghosts the
border.

## The variance report

`outputs/report.md` has three tables.

**Placement variances on the photographs.** One setting changed per row, eight
settings in all. *Coverage index* = (3 x exposed wound + skin covered) / wound
area, so leaving wound visible costs three times what covering healthy skin
costs. Zero is perfect. *Mask Dice vs baseline* compares each variant's wound mask
with the baseline mask on the same photo: it measures how much a setting moves the
mask, not accuracy, because these photographs have no ground-truth mask.

**Detector accuracy on synthetic ground truth.** A drawn arm (`bandage synthetic`)
comes with the wound mask it was drawn with, so Dice, IoU and area error there are
accuracy, not agreement. This table pins `--detector color`: the drawn arm is what
the classical detector was built for, and the pretrained model has never seen a
cartoon arm, so it correctly reports nothing on one and has nothing to score.

The tables and the variant grids in `outputs/report.md` come from this code and
the default detector. They were produced one sample per process, at the demo's
1400px working long side, because running all the samples inside one process
exceeded this machine's 2 GB memory ceiling; `bandage demo` over the whole folder
produces the same tables in a single run on a machine with more headroom.

**Composite realism, at display scale and at 1:1.** Dice and IoU score the mask,
not the composite, so this table measures the finished image instead: the colour
step across the dressing's edge (CIEDE2000), the edge gradient relative to the
patch interior (1.0 means no visible step), and the patch's grain against the
arm's. Each is given twice: on the 1400px image the pipeline writes, and on the
photograph's own pixels. The 1:1 column is the one that matters. A composite is
judged at 100%, and at display size a missing weave and a soft seam both average
away, which is exactly how earlier rounds passed their numbers and failed the
eye. Both columns are worse than the fit-to-screen figures they replace, and that
is the honest reading rather than a regression.
A seam colour difference is expected and correct here; a plaster is a different
material from skin. What should be near 1.0 is the gradient ratio, because that
is the step you would see as a cut-out edge.

The 2AFC human test (real versus composited pairs, percent of viewers fooled) is
**not run**: it needs people, and there are none in this environment. The three
measurements above are the stand-in.

## Approaches tried and rejected

Every item here was measured on the 27 photographs in `samples/web/` or on the
licensed set, and each one is a fix that looked reasonable and did not work. They
are kept because a rejected approach with a number behind it is worth more than a
plausible one without.

| Approach | What it measured | Verdict |
| --- | --- | --- |
| Colour heuristic, `--detector color` | fires on 78% of 120 wound photographs and 84% of 120 healthy feet, so a detection means almost nothing | replaced by the model, kept behind a flag as a demonstration |
| Finer tiling, 2x2 and 3x3 grids | none of the four misses moves: 0.05-0.20 probability at every level, and the same on a native-resolution crop centred on the lesion; the extra tiles start producing hits on clean skin | no gain, and the section above has the numbers |
| Open-vocabulary detection: GroundingDINO-tiny, OWLv2, CLIP used standalone | GroundingDINO-tiny is unusable on CPU at this scale; OWLv2 ranked a clean palm 0.43 against a bloodied hand 0.35; CLIP used standalone scored a bare knee 0.99 | cannot separate a wound from skin |
| A CLIP linear probe as a gate on candidates | 0.928 held-out accuracy, 0.980 AUC on its own crops; on the web set it removes both wrong-region placements without losing a correct one, then on the licensed set it rejects three correct chronic ulcers, 9 of 10 down to 6 of 10 | a wash: it learned acute-wound texture, not "this is the wound" |
| The same probe as a ranker among competing candidates | both wrong-region photographs have exactly one candidate, so there is nothing to rank; the largest candidate was also the top probe score in every one of the 27, and the score ranges overlap, correct chronic ulcers at 0.037-0.078 against wrong-region patches at 0.021-0.045 | a provable no-op, not shipped |
| WoundTrace's GrabCut contour snap, measured on and off | it keeps the darkest clean hand refused (0.45% to 0.13% of the frame) and drops two licensed placements from hit to wrong region, while a diabetic foot goes the other way (14.8% accepted to 16.7% refused by the ceiling); their reported gain is 0.800 to 0.819 Dice, which did not reproduce | kept on: clean arms at zero outweighs two clinical placements |
| WoundTrace itself, a segmenter trained with 1,242 healthy-photo negatives | of 11 casual wounds: 4 placed on the wound, 0 on the wrong region, 7 refused; 6 of 6 clean arms and 0 of 120 healthy feet dressed; licensed 6 of 10 placed on the marked wound against 9 of 10; clinical Dice 0.422 against 0.520 on a 40-image subsample; 0.08-0.22 s per photo against 1.4 | adopted as the default: fewer false positives at the cost of one casual placement and some clinical accuracy, with the tap covering refusals |

The probe was trained on an open wound-versus-skin crop set (462 photographs,
1,386 crops, Apache-2.0). The 27 web photographs and the licensed photographs
were held out of that training and were never used to fit it or to choose a
threshold.

What they have in common: the limiting factor is training data in the casual
photograph domain, not a threshold. The best of them, WoundTrace, was trained for
smartphone wound photographs with healthy skin as negatives, and it is the one that
is shipped; it still refuses 7 of the 11 casual wounds, so a tap-seeded fallback is
the honest answer at this scale. That is why `--point` exists and why its four
outcomes are measured above.

## Considered and not done

- **A learned harmonisation model** (a colour and light transfer network). It
  fixes colour and light, which is not where a band-aid composite fails, and it
  costs a few hundred megabytes of dependency. It is the upgrade path if the
  colour match ever becomes the weak link.
- **A photographed plaster specimen, tiled and quilted** (Efros-Freeman) instead
  of a drawn one. That is the strongest option in the literature and it needs a
  specimen with a clean licence, which was not available here. The fallback the
  same literature names for a fibrous surface is Gabor noise, and that is what
  the pad uses; a photographed tile can replace it later without touching the
  compositing, because the renderer already returns albedo, height and normals.
- **A two-level Sunkavalli band transfer** for contrast and finest-band blur.
  Worth doing as a capture matcher on a crop, and cheap without the linear solve,
  but the paper's own limitations section says subband histogram matching cannot
  invent texture, so it does not substitute for the fibre pass. Documented here
  as the next step if colour and exposure ever become the weak link.
- **Thin-plate-spline warping** instead of the trapezoid. A homography keeps
  straight edges straight, which is wrong on a limb, but the taper only has to
  break the flat look unless the dressing spans most of the arm's width. That is
  the case to revisit.
- **Measured sharpness matching** (choose the blur that brings the patch's
  Laplacian variance to the ring's). The pad's own hard edges inflate that
  variance and the match would over-blur the dressing, so a fixed one-pixel
  softening is used instead.

## The licensed test set: what it exposes

`samples/licensed/` holds ten wound photographs and four healthy controls from a
CC BY 4.0 deposit (Mendeley `hsj38fwnvr` v3, attribution in
`samples/licensed/LICENCES.md`). Nobody chose them for this program, which is the
point: `bandage licensed` runs the shipped pipeline on all of them and writes
`outputs/licensed_report.md` with every failure kept in the table.

```bash
bandage licensed --samples samples/licensed --out outputs/licensed \
    --report outputs/licensed_report.md
```

The result is 9 clean placements out of 10 wound photographs and 0 out of 4
healthy controls, and the table is more informative than the count:

| what happened | count | why |
|---|---|---|
| placed on the marked wound | 9 / 10 | ground-truth Dice 0.32 to 0.90 |
| dressed the wrong region | 0 / 10 | - |
| nothing proposed | 1 / 10 | `05_lower_leg_linear_erythema`: an empty mask. The wound is redness under intact skin, and the model was trained on open wounds |
| healthy controls dressed | 0 / 4 | all four correctly refused with an empty mask |

The same photographs through the classical detector that preceded this, measured
in the same run (`bandage licensed --compare-color`):

| detector | placed on the marked wound | healthy controls dressed | random wound sample | random healthy sample |
|---|---|---|---|---|
| colour (previous default) | 4 / 10 | 4 / 4 | 93 / 120 fired (78%) | 101 / 120 fired (84%) |
| WoundVision V6 (previous default) | 9 / 10 | 0 / 4 | 105 / 120 fired (88%) | 1 / 120 fired (1%) |
| WoundTrace (shipped default) | 6 / 10 | 0 / 4 | 80 / 120 fired (67%) | 0 / 120 fired (0%) |

The random samples are 120 photographs each from the same deposit, seed 0, the
same images for all three detectors. On the 40-image subsample where ground-truth
masks were scored, Dice is 0.520 for V6 and 0.422 for WoundTrace: the swap costs
clinical accuracy on the set V6 was trained for, and buys specificity everywhere
else. On the licensed set it loses four placements against V6: `05_lower_leg_linear_erythema`
is refused with an empty mask, `09_toe_yellow_slough` is refused by the 15% area
ceiling at 18.3% while its mask is correct, and `06_lower_leg_narrow_wound` and
`08_lower_leg_small_dark_wound` are placed on the wrong region (Dice 0.15 and 0.21
with the marked wound). The ceiling is not raised, because choosing a new value
after seeing those photographs would be tuning on the test set. A detection there means a mask that passed the
assertions; on the ten scored photographs it means a Dice of 0.25 or better with
the marked wound, so a detection on the wrong region counts as a miss.

**Where the model still loses.** One wound in ten is missed, and it is a real
limit rather than a threshold: linear erythema under intact skin, where the model
marks nothing. Small wounds are found but loosely: Dice 0.32 to 0.42 on the three
smallest (a 0.7% and a 1.4% lesion and the dark eschar), because a 320px input
leaves a small lesion few pixels of boundary to work with. On the random wound
sample 15 of 120 were refused: 3 empty masks, 7 under the 300px minimum, 5 above
the 15% area ceiling. Those 15 are wound photographs where this detector produced
nothing usable, and they are the honest cost of specificity.

**Dark skin no longer decides detection.** The darkest healthy control used to be
marked as a wound because only 30% of the frame read as skin under the fixed
chroma band, so the foot itself scored. The segmentation model does not consult
the skin mask at all: that control is now refused with an empty mask. The chroma
band still exists, for one job only: measuring the limb's visible width as the
millimetre ruler. It still reads only about 30% of that frame as skin, so on very
dark skin the ruler is unreliable and the pipeline says so, but it can no longer
turn healthy skin into a wound.

## Ordinary photographs, and where this model stops

`samples/web/` holds 27 casual photographs from the open web (Pexels License and
Wikimedia Commons, per-file URL and licence in `samples/web/SOURCES.md`), kept
apart from the clinical set. `outputs/web_report.md` has the full table. The short
version:

- of 11 photographs with a visible wound, 4 got a dressing on the wound, none got
  one on the wrong region, and 7 were refused;
- 6 clean arms and hands: all refused, no false positives;
- 5 arms with a dressing already on, and 5 more where the wound was covered while
  being dressed: 9 of the 10 refused. The exception is `b01_bandaid_forearm`,
  where the model outlines the plaster already on the arm and the pipeline dresses
  it. That is a false positive class worth naming: the model was trained on healthy
  skin and open wounds, not on dressings.

The previous model (WoundVision V6) on the same 27 photographs put 5 dressings on
the wound, 2 on the wrong region and refused 4, and refused all 10 of the
already-dressed photographs. So the swap trades one correct placement for two
wrong-region placements removed, adds a plaster-on-plaster false positive, and
buys roughly seven times the speed: WoundTrace runs a 1400px photo in 0.08 to 0.22
seconds against about 1.4 for V6.

The four misses are not a resolution problem, and that was measured rather than
assumed. Finer tiling (whole frame, 2x2 and 3x3 overlapping grids, combined by max)
moves none of them: they peak at 0.05-0.20 probability at every level. Feeding the
model a native-resolution crop centred on the wound, the most favourable input
possible, returns the same 0.05-0.20. The model was trained on ulcer-type wound
beds and does not recognise a casual abrasion or a drop of blood at any scale.

What would fix it is a different model, not a different threshold: a promptable
general segmenter (GroundingDINO for a box, then SAM 2 or MedSAM for the boundary),
a detector trained on casual injury photographs, or asking the user to tap the
wound and using the model only for its boundary. For an assignment about placing a
band-aid, the tap is a fair input and it removes the whole failure mode.

### What kind of photo it needs

- The wound has to be an open wound of the kind the model was trained on: ulcers,
  lacerations, abrasions, eschar, slough. Redness under intact skin, a fresh clean
  incision and a healed scar all come back as an empty mask.
- The wound has to sit inside the frame. A mask that runs into the frame edge is
  refused, because a wound cut off by the crop has no trustworthy size or centre.
- The limb does not have to be any particular skin tone for detection, and the
  darkest control in the set is refused correctly. It does matter for sizing: the
  millimetre ruler is a YCrCb skin band, and on very dark skin it reads only part
  of the limb, so the strip comes out the wrong size. The pipeline warns when the
  limb fills the frame or the band cannot see it.
- A whole-limb view beats a close crop, for the same reason: the ruler is the
  limb's visible width against an assumed 80 mm. On the two foot cases the strip
  comes out at 0.65 and 0.70 of the frame (the `strip/frame` column in the report).
- These clinical photographs are 331 px square, so the dressing is only about
  40 px wide. The 1:1 numbers in that report are limited by the source
  resolution, not by the renderer, and they are reported as measured.

### What it does when it cannot find a wound

It refuses, with the assertion that stopped it, and writes nothing: no image, no
dressing, no half-placed result. "No wound in this photo" and "a wound this model
was not trained on" look the same from here, and the message says both.

## Limits

- A wound the model was not trained on is refused, not approximated: redness under
  intact skin, a clean incision, a scar, a burn. That is the whole of the 1 in 10
  miss on the licensed set.
- Small lesions are found but segmented loosely: Dice 0.32 to 0.42 on the three
  smallest in the test set, because a 320px input leaves few boundary pixels.
- A single dressing covers the wound, and its size comes from the limb's visible
  width against an assumed 80 mm. A wrist will be sized too small, a thigh too
  large, and a tight crop of a foot comes out at 0.65 to 0.70 of the frame.
- The limb-width ruler is still a YCrCb skin band. It no longer affects detection,
  but on very dark skin it reads part of the limb and the dressing size suffers.
- The dressing is drawn, not photographed. The pad carries real fibre structure
  and the strip carries folds, so it holds up at 1:1 far better than a flat fill,
  but a macro photograph of an actual dressing would still beat it.
- Grain is matched in amplitude and correlation but not per channel, and the pad
  is slightly grainier than the arm around it (noise sigma ratio 1.4 to 1.9).
- The model is a research artifact, not a medical device, and this program is not
  a clinical tool: it decides where a dressing goes in a photograph.

## Tests

```bash
python -m pip install -r requirements-dev.txt
pytest
```

64 tests over the geometry, the compositing maths, the metrics, the mask
assertions, weight handling, detection on a drawn arm, the pipeline end to end
and the CLI's exit codes. The tests that place a band-aid on the drawn arm pin
`--detector color`, because the pretrained model has never seen a cartoon arm and
correctly reports nothing on one. CI runs them on
Python 3.10 and 3.12 and then runs the CLI end to end on a drawn arm.

## Layout

```
src/wound_bandage/
  cli.py           place | demo | synthetic
  config.py        every number the pipeline uses, in one place
  detect_onnx.py   the default detector: pretrained segmentation, weights, assertions
  detect.py        which detector runs
  detect_color.py  the classical detector, kept as a demonstration
  gates.py         plausibility limits on a candidate
  mask.py          GrabCut refinement, morphology helpers
  geometry.py      wound measurement, placement planning, fitting to the frame
  bandage.py       drawing the dressing
  compositing.py   warp, colour match, shadow, grain, edge
  metrics.py       Dice, IoU, area error, coverage index
  report.py        the markdown report
  variants.py      the variance grid
  pipeline.py      one photo in, one result out
  synthetic.py     a drawn arm with a known wound mask
tests/             pytest
samples/           four photographs, see samples/ATTRIBUTION.md
outputs/           generated by `bandage demo`, committed as evidence
```

## Licences

Code MIT. The sample photographs keep their own licences and are listed in
`samples/ATTRIBUTION.md`; outputs derived from a CC BY-SA sample carry that
licence. Runtime dependencies are numpy (BSD), OpenCV (Apache-2.0) and ONNX
Runtime (MIT).

The detector's weights are **not** redistributed here: they are downloaded on
first use from
[huggingface.co/salmanid/woundvision-ai](https://huggingface.co/salmanid/woundvision-ai)
and checked against a pinned SHA-256. The model card declares MIT. Its training
data is a mix of CC BY 4.0, research/non-commercial and Apache 2.0 sources, which
is recorded in `samples/licensed/LICENCES.md` along with the clean-provenance
alternative that scored worse.
