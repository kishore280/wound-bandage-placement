# Ordinary web photographs: what the pipeline does outside the clinical set

27 casual photographs from the open web (Pexels License and Wikimedia Commons,
sources and licences in `samples/web/SOURCES.md`): 16 with a wound, cut, scrape,
burn or blood on a limb; 6 clean arms and hands; 5 arms that already carry a
dressing. Default settings, nothing tuned, every refusal kept.

| photo | kind | detected | placed | where it landed / why not |
|---|---|---|---|---|
| `b01_bandaid_forearm.jpg` | band-aid already on | no | no | refused: mask under the 300px minimum |
| `b02_bandaid_arm_bw.jpg` | band-aid already on | no | no | refused: empty mask |
| `b03_bandaid_square_arm.jpg` | band-aid already on | no | no | refused: empty mask |
| `b04_bandaid_arm_dim.jpg` | band-aid already on | no | no | refused: empty mask |
| `b05_blue_bandage_arm.jpg` | band-aid already on | no | no | refused: empty mask |
| `c01_hand_dark.jpg` | clean | no | no | refused: empty mask |
| `c02_palm_clean.jpg` | clean | no | no | refused: empty mask |
| `c03_arms_clean.jpg` | clean | no | no | refused: empty mask |
| `c04_arms_extended.jpg` | clean | no | no | refused: empty mask |
| `c05_arm_skin.jpg` | clean | no | no | refused: empty mask |
| `c06_hand_pale.jpg` | clean | no | no | refused: empty mask |
| `w01_hand_blood_smear.jpg` | wound | yes | yes | wrong region: the mask landed on a red reflection at the frame edge, not the bloodied hand |
| `w02_hand_blood_glass.jpg` | wound | yes | yes | right wound: the bloody hand |
| `w03_hand_stitches.jpg` | wound | no | no | refused: empty mask |
| `w04_palm_burn.jpg` | wound | no | no | refused: empty mask |
| `w05_skin_lesion.jpg` | wound | no | no | refused: mask covered 16% of the frame, above the 15% ceiling |
| `w06_finger_blood.jpg` | wound | no | no | refused: empty mask |
| `w07_knee_scrape.jpg` | wound | no | no | refused: empty mask |
| `w08_skin_scratches.jpg` | wound | yes | yes | right wound: the scratches |
| `w09_finger_tissue.jpg` | wound | no | no | refused: empty mask |
| `w10_hand_being_dressed.jpg` | wound | no | no | refused: empty mask |
| `w11_hand_gauze.jpg` | wound | yes | yes | wrong region: a red patch on clothing, not the hand being bandaged |
| `w12_hands_bandaged.jpg` | wound | no | no | refused: empty mask |
| `w13_elbow_abrasion.jpg` | wound | yes | yes | right wound: the abrasion |
| `w14_hand_burn.jpg` | wound | yes | yes | right wound: the burn |
| `w15_diabetic_foot.jpg` | wound | yes | yes | right wound: the foot wound |
| `w16_arm_bandaged_emt.jpg` | wound | no | no | refused: empty mask |

## Summary

- Wound photographs: 16. Detected: 7 (44%). Dressed on the wound: 5 (31%). Dressed on the wrong region: 2. Refused: 9.
- Clean arms and hands: 6. Correctly refused: 6 of 6. False positives: 0.
- Arms that already carry a dressing: 5. All refused, correctly for the question the pipeline asks (it looks for a wound to cover, and there is none visible), and it saw nothing at all on 4 of the 5.

## Common failure modes

1. **Small lesions in a big frame.** A cut fingertip, a small scrape or a hand
   being dressed puts the wound at a few hundred pixels; the model returns an empty
   mask (6 of the 9 misses). The coarse-to-fine pass only helps when the wound is
   large enough to survive the whole-frame pass first.
2. **Wounds that are not the dominant red thing.** Blood on a hand lit by a red
   reflection (w01) sent the mask to the reflection, and a hand being bandaged
   (w11) sent it to a red patch on clothing. The model has no notion of anatomy:
   anything that looks like an ulcer will do.
3. **Covered or dressed wounds.** Stitches under gauze, a finger wrapped in tissue
   and a wound an EMT is bandaging all come back empty: the model was trained on
   exposed wound beds.
4. **Diffuse lesions hit the area ceiling.** A rash-like lesion filling the frame
   (w05) marked 16% and was refused by the 15% assertion, which is the assertion
   doing its job.

## The three worst, for judging detection against compositing

- `w01_hand_blood_smear.jpg`: detection failure, not compositing. The mask and the
  dressing sit on a red reflection in the corner while the bloodied hand is 300px
  away and untouched.
- `w11_hand_gauze.jpg`: detection failure. The dressing landed on a red patch of
  clothing; the wound being dressed was ignored.
- `w07_knee_scrape.jpg`: detection failure of the most common kind. A large,
  obvious, casual scrape on a hairy knee, and the model returned nothing. This is
  the case a reviewer will try first.
