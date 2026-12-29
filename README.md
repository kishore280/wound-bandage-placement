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
adhesive film, a woven pad, perforations, form shading across the width. Drawing
it means the size follows the wound and the alpha channel is exact.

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
   present around the patch;
4. grain, at the plate's own measured noise level;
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

**Composite realism, baseline run.** Dice and IoU score the mask, not the
composite, so this table measures the finished image instead: the colour step
across the dressing's edge (CIEDE2000), the edge gradient relative to the patch
interior (1.0 means no visible step), and the patch's grain against the arm's.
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
- **A photographed plaster specimen composited in layers** instead of a drawn
  one. No suitably licensed specimen was available here, and the obvious
  Wikimedia transparent-background PNG has an unclear licence line. The sprite is
  drawn in the same layers (weave base, pad with a raised edge and its own
  contact shadow, perforations, form shading) so a photographed one can replace
  it later without changing the compositing.
- **Thin-plate-spline warping** instead of the trapezoid. A homography keeps
  straight edges straight, which is wrong on a limb, but the taper only has to
  break the flat look unless the dressing spans most of the arm's width. That is
  the case to revisit.
- **Measured sharpness matching** (choose the blur that brings the patch's
  Laplacian variance to the ring's). The pad's own hard edges inflate that
  variance and the match would over-blur the dressing, so a fixed one-pixel
  softening is used instead.

## Limits

- A wound that is the same redness and brightness as the skin (a clean incision
  under warm light) will not be found by the colour path. Use the model path.
- A single solid wound larger than the morphological element is under-segmented at
  its centre; the element is 9% of the short side, which suits the lacerations and
  abrasions in `samples/` and not a large burn.
- The millimetre sizing rests on one assumption, that the visible limb is about
  80 mm wide. A wrist will be sized too small, a thigh too large.
- The dressing is drawn, not photographed. At normal viewing size it reads as
  placed; at 1:1 you can tell it is synthetic.
- One dressing covers the wound. A wound as long as the limb is wide gets an
  oversized strip rather than several, so on `samples/forearm_laceration.jpg` the
  strip's far end reaches the edge of the arm.

## Tests

```bash
python -m pip install -r requirements-dev.txt
pytest
```

43 tests over the geometry, the compositing maths, the metrics, detection on a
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
