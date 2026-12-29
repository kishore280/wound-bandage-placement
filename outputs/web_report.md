# Ordinary web photographs

27 casual photographs from the open web (Pexels License and Wikimedia Commons, per-file source and licence in `samples/web/SOURCES.md`). Default settings, detector `trace`, every refusal kept.

The set was inspected at full resolution before it was scored. One file named as a knee scrape has no wound in it, one is a vascular lesion rather than an open wound, and three show a wound covered while it is being dressed. Those are correct refusals and are counted as such.

| photo | what it shows | detected | placed | outcome |
|---|---|---|---|---|
| `b01_bandaid_forearm.jpg` | dressing already on the skin | yes | yes | false positive: the mask is the plaster already on the arm, and the pipeline dresses it |
| `b02_bandaid_arm_bw.jpg` | dressing already on the skin | no | no | correct refusal |
| `b03_bandaid_square_arm.jpg` | dressing already on the skin | no | no | correct refusal |
| `b04_bandaid_arm_dim.jpg` | dressing already on the skin | no | no | correct refusal |
| `b05_blue_bandage_arm.jpg` | dressing already on the skin | no | no | correct refusal |
| `c01_hand_dark.jpg` | clean arm or hand | no | no | correct refusal: the model found a 0.13% region, under the 0.15% floor |
| `c02_palm_clean.jpg` | clean arm or hand | no | no | correct refusal |
| `c03_arms_clean.jpg` | clean arm or hand | no | no | correct refusal |
| `c04_arms_extended.jpg` | clean arm or hand | no | no | correct refusal |
| `c05_arm_skin.jpg` | clean arm or hand | no | no | correct refusal |
| `c06_hand_pale.jpg` | clean arm or hand | no | no | correct refusal |
| `w01_hand_blood_smear.jpg` | visible wound | no | no | refused: the blood is spread thin on the palm and the model marks nothing |
| `w02_hand_blood_glass.jpg` | visible wound | no | no | refused: a bloody hand behind glass; the model marks nothing |
| `w03_hand_stitches.jpg` | visible wound | no | no | refused: a small incision half-hidden under gloved hands |
| `w04_palm_burn.jpg` | visible wound | yes | yes | dressed on the wound: the scorch mark on the palm |
| `w05_skin_lesion.jpg` | no open wound | no | no | correct refusal: a diffuse vascular lesion covering a quarter of the frame, refused by the 15% ceiling |
| `w06_finger_blood.jpg` | visible wound | no | no | refused: a drop of blood on a fingertip, a few dozen pixels |
| `w07_knee_scrape.jpg` | no open wound | no | no | correct refusal: at full resolution this is a hairy knee with no wound in it; the file name is wrong, not the pipeline |
| `w08_skin_scratches.jpg` | visible wound | yes | yes | dressed on the wound: the scratches |
| `w09_finger_tissue.jpg` | visible wound | no | no | refused: a blood spot under a tissue, mostly occluded |
| `w10_hand_being_dressed.jpg` | wound covered while being dressed | no | no | correct refusal: gauze is being applied over the wound, nothing exposed to segment |
| `w11_hand_gauze.jpg` | visible wound | no | no | refused: the red patch is on clothing and the model marks nothing on the hand |
| `w12_hands_bandaged.jpg` | wound covered while being dressed | no | no | correct refusal: the wound is under the dressing being applied |
| `w13_elbow_abrasion.jpg` | visible wound | yes | yes | dressed on the wound: the abrasion |
| `w14_hand_burn.jpg` | visible wound | yes | yes | dressed on the wound: the burn |
| `w15_diabetic_foot.jpg` | visible wound | no | no | refused: the mask covers the necrotic area correctly; refused by the 15% ceiling at 16.6% |
| `w16_arm_bandaged_emt.jpg` | wound covered while being dressed | no | no | correct refusal: a bandage is being wrapped on the arm, at distance |

## Counts

- Visible wounds: 11. Dressed: 4. Refused: 7.
- Clean arms and hands: 6. Dressed: 0.
- Dressing: 5. Dressed: 1.
- Covered: 3. Dressed: 0.
- No wound: 2. Dressed: 0.
