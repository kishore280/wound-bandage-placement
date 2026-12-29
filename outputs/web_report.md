# Ordinary web photographs: what the pipeline does outside the clinical set

27 casual photographs from the open web (Pexels License and Wikimedia Commons,
sources and licences in `samples/web/SOURCES.md`). Default settings, nothing
tuned, every refusal kept.

**This table was produced with the previous default detector, WoundVision V6.**
The shipped default is now WoundTrace, and its numbers on the same 27 photographs
are in the README: 4 of the 11 visible wounds placed, none on the wrong region, 7
refused, 0 of 6 clean arms dressed, and one new false positive on a photograph of
an arm already wearing a band-aid. V6's rows below are kept as the "before" record
rather than regenerated, because the point of the table is the before.

Every photo was inspected again at full resolution after the first run, and that
first pass had mislabelled some of them: one image named as a knee scrape has no
wound in it at all, one is a vascular lesion rather than an open wound, and three
show a wound covered while it is being dressed. Those are correct refusals, and
counting them as detector failures would mislead whoever reads this. The table
uses the second, corrected reading.

| photo | what it actually shows | detected | placed | outcome |
|---|---|---|---|---|
| `b01_bandaid_forearm.jpg` | dressing already on the skin | no | no | correct refusal |
| `b02_bandaid_arm_bw.jpg` | dressing already on the skin | no | no | correct refusal |
| `b03_bandaid_square_arm.jpg` | dressing already on the skin | no | no | correct refusal |
| `b04_bandaid_arm_dim.jpg` | dressing already on the skin | no | no | correct refusal |
| `b05_blue_bandage_arm.jpg` | dressing already on the skin | no | no | correct refusal |
| `c01_hand_dark.jpg` | clean arm or hand | no | no | correct refusal |
| `c02_palm_clean.jpg` | clean arm or hand | no | no | correct refusal |
| `c03_arms_clean.jpg` | clean arm or hand | no | no | correct refusal |
| `c04_arms_extended.jpg` | clean arm or hand | no | no | correct refusal |
| `c05_arm_skin.jpg` | clean arm or hand | no | no | correct refusal |
| `c06_hand_pale.jpg` | clean arm or hand | no | no | correct refusal |
| `w01_hand_blood_smear.jpg` | visible wound | yes | yes | wrong region: the mask landed on a red reflection at the frame edge, not the bloodied hand |
| `w02_hand_blood_glass.jpg` | visible wound | yes | yes | right wound: the bloody hand |
| `w03_hand_stitches.jpg` | visible wound | no | no | refused: empty mask; the wound is a small incision half-hidden under gloved hands |
| `w04_palm_burn.jpg` | visible wound | no | no | refused: empty mask; a small scorch mark among soot, and at a 3x3 tile grid the model does fire on it, 301px |
| `w05_skin_lesion.jpg` | no open wound | no | no | correct refusal: a diffuse vascular lesion covering 16% of the frame, above the 15% ceiling |
| `w06_finger_blood.jpg` | visible wound | no | no | refused: empty mask; a drop of blood on a fingertip, a few dozen pixels |
| `w07_knee_scrape.jpg` | no open wound | no | no | correct refusal: at full resolution this is a hairy knee with no wound in it; the file name was wrong, not the pipeline |
| `w08_skin_scratches.jpg` | visible wound | yes | yes | right wound: the scratches |
| `w09_finger_tissue.jpg` | visible wound | no | no | refused: empty mask; a blood spot under a tissue, mostly occluded |
| `w10_hand_being_dressed.jpg` | wound covered | no | no | correct refusal: gauze is being applied over the wound, nothing exposed to segment |
| `w11_hand_gauze.jpg` | visible wound | yes | yes | wrong region: a red patch on clothing, not the hand being bandaged |
| `w12_hands_bandaged.jpg` | wound covered | no | no | correct refusal: the wound is under the dressing being applied |
| `w13_elbow_abrasion.jpg` | visible wound | yes | yes | right wound: the abrasion |
| `w14_hand_burn.jpg` | visible wound | yes | yes | right wound: the burn |
| `w15_diabetic_foot.jpg` | visible wound | yes | yes | right wound: the foot wound |
| `w16_arm_bandaged_emt.jpg` | wound covered | no | no | correct refusal: a bandage is being wrapped on the arm, at distance |

## Summary

- **Wounds actually visible in the photo: 11.** Dressed on the wound: 5 (45%). Dressed on the wrong region: 2. Refused: 4.
- **Photographs with no visible wound (5: one vascular lesion, one bare knee, three wounds covered while being dressed).** Correctly refused: all 5.
- **Clean arms and hands: 6.** Correctly refused: 6 of 6. False positives: 0.
- **Arms already carrying a dressing: 5.** All refused, and it saw nothing at all on 4 of the 5.

## The dominant cause is the model, not the resolution

Four visible wounds were missed: a small incision under gloved hands, a scorch
mark among soot, a drop of blood on a fingertip, and a blood spot under a tissue.
Two things were measured before blaming the tiling.

1. **Finer tiling barely moves them.** Whole frame, 2x2 and 3x3 overlapping grids,
   combined by max: the knee, the stitches, the fingertip and the tissue all peak
   at 0.05-0.20 probability at every level. Only the soot patch responds, reaching
   301px at 3x3, one pixel over the 300px floor.
2. **A native-resolution crop centred on the wound gets the same answer.** Fed the
   wound region at its own pixel scale, the most favourable input there is, the
   model returns a maximum probability of 0.05-0.20 and no region at all.

So the clinical model does not recognise a casual abrasion or a drop of blood at
any scale. It was trained on ulcer-type wound beds, and that appearance is not the
appearance of an ordinary cut in a phone photo. No tiling or threshold change
fixes it honestly.

## What would work

- **A promptable general segmenter**: GroundingDINO for a text box, then SAM 2 or
  MedSAM for the boundary. That is the standard answer for arbitrary photographs;
  it needs torch and a few hundred MB, and it is what the earlier `--detector
  model` path sketched before it was deleted as unverified.
- **Or a detector trained on casual injury photographs** rather than clinical
  ulcer datasets, which fixes the appearance gap directly.
- **Or a different problem statement**: have the user tap the wound, and use the
  model only for the boundary. For an assignment about placing a band-aid, a tap
  is a fair input and it removes the whole failure mode.

## The two wrong-region placements

`w01_hand_blood_smear.jpg` and `w11_hand_gauze.jpg` are detection failures rather
than compositing failures: in both, the mask and the dressing sat on a red object
that was not the wound (a reflection, a patch of clothing) while the wound went
untouched. The model has no anatomy prior, so anything ulcer-shaped wins.

## Area floor, tested rather than assumed

Lowering the 300px floor would not recover any of the four misses: they produce no
region at all, not a small one. It would however start admitting clean skin: at a
3x3 tile grid the crossed-arms photo produces a 133px region, and a floor of 150px
would let it through. The floor stays at 300px, and that is the measurement it is
based on.

## Seeded mode on the four automatic misses

`--point X,Y` names the wound; the pipeline snaps the tap to the strongest local
anomaly within the radius and finds the boundary in a crop around it.

| photo | automatic | seeded | path | coverage index | wound exposed |
|---|---|---|---|---|---|
| `w06_finger_blood.jpg` | refused (empty mask) | placed | seeded-refinement | 1.98 | 0.0% |
| `w04_palm_burn.jpg` | refused (empty mask) | placed | seeded-refinement | 2.25 | 0.0% |
| `w03_hand_stitches.jpg` | refused (empty mask) | placed | seeded-refinement | 1.91 | 0.0% |
| `w09_finger_tissue.jpg` | refused (empty mask) | placed | seeded-refinement | 1.54 | 0.0% |

Three taps on clean skin (`c02_palm_clean`, `c01_hand_dark`, `c05_arm_skin`) all
refuse: the model found nothing, GrabCut found no boundary and the local contrast
region was empty. The coverage index is above 1 because a standard 72x19 mm strip
is much larger than a 10px lesion; that is a sizing limitation, not a mask error,
and the wound is fully covered in all four.

All four went through the refinement path rather than the model: inside the crop
the model returns 0.03-0.93 probability but a region near the tap only on the soot
patch in `w04`, and even there the refinement took over.
