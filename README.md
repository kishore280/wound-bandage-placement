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

## The two detector paths

| path | flag | needs | what it is |
| --- | --- | --- | --- |
| colour (default) | `--detector color` | nothing beyond `requirements.txt` | classical: skin chroma, top-hat redness, gates, GrabCut |
| model | `--detector model` | `pip install -r requirements-model.txt` plus a few hundred MB of weights | GroundingDINO text prompt + SAM point prompt |

The default path is the guaranteed one: it runs with no download and no GPU, and
every number in `outputs/report.md` comes from it. The model path is the upgrade
for photos where colour does not separate the wound from the skin; it is
implemented but **not exercised by the tests or by this report**, because the
checkpoints are not part of this repository. Treat it as unverified.

## How it works

**Detect.** The arm is found with a broad YCrCb skin mask (wide enough to hold
warm indoor light, where skin sits at Cr 180 and Cb 76). Each pixel is then
compared with its own neighbourhood rather than with a global colour: a
morphological opening of the a\* channel and a closing of L\* give the local
background, and the residual is a white top-hat on redness plus a weighted black
top-hat on darkness. A Gaussian reference was tried first and marked the shaded
side of the limb as a wound, which is why the reference is morphological.

**Gate.** A candidate has to be 0.15% to 15% of the frame, at least 2.5 Lab units
redder than the ring of skin around it, one solid blob (solidity 0.35), and clear
of the frame edge. The floor is 0.15% rather than a rounder number because a 1 cm
laceration on a full-frame arm photo is well under 0.5% of the frame. A rejected
candidate reports which number it failed, so the message says why.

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
accuracy, not agreement. Baseline Dice 0.93, IoU 0.87, area error 14%.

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

The result is 4 clean placements out of 20 photographs, and the table is more
informative than the count:

| what happened | count | why |
|---|---|---|
| placed on the marked wound | 4 / 10 | all four are lower-limb wounds with a clear red or dark centre |
| dressed the wrong region | 3 / 10 | the detector found something (a scrape, a fold, the wound's rim) but not the marked wound |
| nothing proposed | 1 / 10 | the wound scored below the threshold: slough-covered, so it is not redder than the skin |
| gate rejected the wound | 2 / 10 | both rejected for running into the frame edge, because the crops cut the limb |
| healthy controls dressed | 4 / 4 | every healthy foot got a band-aid |
| FUSeg (numbers only) | 6 / 6 fired | detected and placed, but there is no mask to score against |

Two findings matter more than the rest.

**The gates do not reject healthy skin.** On 120 random wound photographs the
detector fires on 78%; on 120 random healthy feet it fires on 84%. A detection
here is not evidence of a wound: on this dataset the colour path is close to
indiscriminate, and the gates that were supposed to stop a false positive stop
nothing. On the four healthy controls it placed a dressing on a foot with no
wound in every case.

**Dark skin defeats the skin model.** The skin mask is a fixed YCrCb chroma band.
On the darkest healthy control only 30% of the frame reads as skin, so the foot
itself is treated as non-skin and then scored as a wound: the whole foot was
marked, and the dressing landed mid-foot. The band was widened in round two to
hold warm indoor light, but it was never checked against dark skin, and that is
the largest correctness gap in the detector.

### What kind of photo it needs

- The wound has to be redder or darker than the skin around it. A slough-covered
  or pale ulcer with no red margin is not found.
- The wound has to sit inside the frame. Anything touching the edge is rejected
  by design, so a close crop that cuts the wound is a guaranteed miss.
- The limb has to be recognisably skin under the chroma band: light to medium
  tones, neutral to warm light. Dark skin and strong colour casts break it.
- The photo has to be a whole-limb view, not a close crop. The millimetre sizing
  reads the limb's visible width as 80 mm, so on a tight crop of a foot the strip
  is sized from the wrong ruler and comes out large (the `strip/frame` column in
  the report shows it: 0.57 to 0.65 of the frame on the two foot cases). The
  pipeline now warns when the limb fills the frame.
- These clinical photographs are 331 px square, so the dressing is only about
  40 px wide. The 1:1 numbers in that report are limited by the source
  resolution, not by the renderer, and they are reported as measured.

### What it does when it cannot find a wound

It refuses, with the number that stopped it, and writes nothing: no image, no
dressing, no half-placed result. `--detector model` is the fallback for a photo
the colour path cannot separate, and it is unverified (see below).

## Limits

- A wound that is the same redness and brightness as the skin (a clean incision
  under warm light) will not be found by the colour path. Use the model path.
- A single solid wound larger than the morphological element is under-segmented at
  its centre; the element is 9% of the short side, which suits the lacerations and
  abrasions in `samples/` and not a large burn.
- The millimetre sizing rests on one assumption, that the visible limb is about
  80 mm wide. A wrist will be sized too small, a thigh too large.
- The dressing is drawn, not photographed. The pad now carries real fibre
  structure and the strip carries folds, so it holds up at 1:1 far better than a
  flat fill, but a macro photograph of an actual dressing would still beat it.
- Grain is matched in amplitude and correlation but not per channel, and the pad
  is slightly grainier than the arm around it (noise sigma ratio 1.4 to 1.9).
- One dressing covers the wound. A wound as long as the limb is wide gets an
  oversized strip rather than several, so on `samples/forearm_laceration.jpg` the
  strip's far end reaches the edge of the arm.

## Tests

```bash
python -m pip install -r requirements-dev.txt
pytest
```

49 tests over the geometry, the compositing maths, the metrics, detection on a
drawn arm, the pipeline end to end and the CLI's exit codes. CI runs them on
Python 3.10 and 3.12 and then runs the CLI end to end on a drawn arm.

## Layout

```
src/wound_bandage/
  cli.py           place | demo | synthetic
  config.py        every number the pipeline uses, in one place
  detect_color.py  the default detector
  detect_model.py  GroundingDINO + SAM, optional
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
licence. Runtime dependencies are numpy (BSD) and OpenCV (Apache-2.0). The
optional model path uses transformers (Apache-2.0), GroundingDINO and SAM
(Apache-2.0). No code was copied from GPL or unlicensed wound-segmentation
projects; the ideas (SAM for the mask, a band-aid composite, a coverage metric)
are reimplemented.
