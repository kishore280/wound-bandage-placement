# Licensed wound photographs: what breaks and why

Every row is the shipped pipeline, default settings, run on a photograph nobody chose for this program. The default detector is the pretrained segmentation model; the comparison section below runs the same photographs through the classical colour detector that preceded it. Seam and gradient numbers are computed on the photograph's own pixels; these photographs are 331 px square, so the dressing is only about 40 px wide and the 1:1 judgement here is limited by the source resolution, not by the renderer.

## Detector comparison

Both rows are the same photographs, the same downstream pipeline and the same settings; only the source of the wound mask differs. *Placed on the marked wound* means a ground-truth Dice of 0.25 or better, so it counts a detection that landed on the wrong region as a miss.

| detector | placed on the marked wound | true positive rate | healthy controls dressed | false positive rate | mean GT Dice |
|---|---|---|---|---|---|
| colour (previous default) | 4 / 10 | 40% | 4 / 4 | 100% | 0.35 |
| pretrained segmentation (new default) | 9 / 10 | 90% | 0 / 4 | 0% | 0.62 |

Detection rate on the same random samples (detection only):

| folder | colour fired | segmentation fired |
|---|---|---|
| wound_main | 93 / 120 (78%) | 105 / 120 (88%) |
| Nomal | 101 / 120 (84%) | 1 / 120 (1%) |

Photographs whose outcome changed:

| photo | colour | segmentation | GT Dice colour -> segmentation |
|---|---|---|---|
| 02_limb_elongated_ulcer.jpg | dressed the wrong region (Dice 0.00 with the marked wound) | hit | 0.00 -> 0.64 |
| 03_lower_leg_sloughy_ulcer.jpg | false negative (nothing proposed) | hit | - -> 0.80 |
| 04_lower_leg_red_ulcer.jpg | hit | hit | 0.76 -> 0.90 |
| 05_lower_leg_linear_erythema.jpg | dressed the wrong region (Dice 0.07 with the marked wound) | false negative (nothing proposed) | 0.07 -> - |
| 06_lower_leg_narrow_wound.jpg | false negative (gate rejected the wound) | hit | - -> 0.76 |
| 08_lower_leg_small_dark_wound.jpg | false negative (gate rejected the wound) | hit | - -> 0.34 |
| 09_toe_yellow_slough.jpg | dressed the wrong region (Dice 0.20 with the marked wound) | hit | 0.20 -> 0.85 |
| h1_healthy_foot_dark.jpg | false positive (no wound in this photo) | correct rejection | - -> - |
| h2_healthy_foot_mid.jpg | false positive (no wound in this photo) | correct rejection | - -> - |
| h3_healthy_foot_pale.jpg | false positive (no wound in this photo) | correct rejection | - -> - |
| h4_healthy_foot_midsole.jpg | false positive (no wound in this photo) | correct rejection | - -> - |

## Lower limbs and arms

| photo | detected | placed | GT Dice | seam dE00 | gradient ratio | strip/frame | gate | verdict |
|---|---|---|---|---|---|---|---|---|
| 01_forearm_small_round.jpg | yes | yes | 0.42 | 9.53 | 2.51 | 0.30 | - | hit |
| 02_limb_elongated_ulcer.jpg | yes | yes | 0.64 | 0.81 | 3.02 | 0.64 | - | hit |
| 03_lower_leg_sloughy_ulcer.jpg | yes | yes | 0.80 | 12.48 | 0.93 | 0.45 | - | hit |
| 04_lower_leg_red_ulcer.jpg | yes | yes | 0.90 | 4.18 | 1.67 | 0.57 | - | hit |
| 05_lower_leg_linear_erythema.jpg | no | no | - | - | - | - | empty mask | false negative (nothing proposed) |
| 06_lower_leg_narrow_wound.jpg | yes | yes | 0.76 | 41.86 | 3.66 | 0.52 | - | hit |
| 07_lower_leg_long_laceration.jpg | yes | yes | 0.58 | 29.40 | 5.06 | 0.53 | - | hit |
| 08_lower_leg_small_dark_wound.jpg | yes | yes | 0.34 | 8.34 | 1.48 | 0.22 | - | hit |

## Feet (a foot is not the target: the limb-width ruler assumes an arm)

| photo | detected | placed | GT Dice | seam dE00 | gradient ratio | strip/frame | gate | verdict |
|---|---|---|---|---|---|---|---|---|
| 09_toe_yellow_slough.jpg | yes | yes | 0.85 | 1.95 | 1.31 | 0.70 | - | hit |
| 10_foot_dark_eschar.jpg | yes | yes | 0.32 | 0.94 | 1.34 | 0.65 | - | hit |

## Healthy controls (no wound present)

| photo | detected | placed | GT Dice | seam dE00 | gradient ratio | strip/frame | gate | verdict |
|---|---|---|---|---|---|---|---|---|
| h1_healthy_foot_dark.jpg | no | no | - | - | - | - | empty mask | correct rejection |
| h2_healthy_foot_mid.jpg | no | no | - | - | - | - | empty mask | correct rejection |
| h3_healthy_foot_pale.jpg | no | no | - | - | - | - | empty mask | correct rejection |
| h4_healthy_foot_midsole.jpg | no | no | - | - | - | - | empty mask | correct rejection |

## Detection rate on random samples

Detection only, no placement: `fired` counts photographs where the detector produced a mask that passed its assertions.

| folder | sampled | detector fired | rate | rejections |
|---|---|---|---|---|
| wound_main | 120 | 105 | 88% | area fraction (above ceiling) 5, empty mask 3, too small 7 |
| Nomal | 120 | 1 | 1% | empty mask 116, too small 3 |

