# Licensed wound photographs: what breaks and why

Every row is the shipped pipeline, default settings, run on a photograph nobody chose for this program. The default detector is the pretrained segmentation model; the comparison section below runs the same photographs through the classical colour detector that preceded it. Seam and gradient numbers are computed on the photograph's own pixels; these photographs are 331 px square, so the dressing is only about 40 px wide and the 1:1 judgement here is limited by the source resolution, not by the renderer.

## Detector comparison

Both rows are the same photographs, the same downstream pipeline and the same settings; only the source of the wound mask differs. *Placed on the marked wound* means a ground-truth Dice of 0.25 or better, so it counts a detection that landed on the wrong region as a miss.

| detector | placed on the marked wound | true positive rate | healthy controls dressed | false positive rate | mean GT Dice |
|---|---|---|---|---|---|
| colour (previous default) | 4 / 10 | 40% | 4 / 4 | 100% | 0.35 |
| pretrained segmentation (new default) | 6 / 10 | 60% | 0 / 4 | 0% | 0.47 |

Photographs whose outcome changed:

| photo | colour | segmentation | GT Dice colour -> segmentation |
|---|---|---|---|
| 01_forearm_small_round.jpg | hit | hit | 0.47 -> 0.29 |
| 02_limb_elongated_ulcer.jpg | dressed the wrong region (Dice 0.00 with the marked wound) | hit | 0.00 -> 0.54 |
| 03_lower_leg_sloughy_ulcer.jpg | false negative (nothing proposed) | hit | - -> 0.60 |
| 05_lower_leg_linear_erythema.jpg | dressed the wrong region (Dice 0.07 with the marked wound) | false negative (nothing proposed) | 0.07 -> - |
| 06_lower_leg_narrow_wound.jpg | false negative (gate rejected the wound) | dressed the wrong region (Dice 0.15 with the marked wound) | - -> 0.15 |
| 07_lower_leg_long_laceration.jpg | hit | hit | 0.57 -> 0.86 |
| 08_lower_leg_small_dark_wound.jpg | false negative (gate rejected the wound) | dressed the wrong region (Dice 0.21 with the marked wound) | - -> 0.21 |
| 09_toe_yellow_slough.jpg | dressed the wrong region (Dice 0.20 with the marked wound) | false negative (gate rejected the wound) | 0.20 -> - |
| h1_healthy_foot_dark.jpg | false positive (no wound in this photo) | correct rejection | - -> - |
| h2_healthy_foot_mid.jpg | false positive (no wound in this photo) | correct rejection | - -> - |
| h3_healthy_foot_pale.jpg | false positive (no wound in this photo) | correct rejection | - -> - |
| h4_healthy_foot_midsole.jpg | false positive (no wound in this photo) | correct rejection | - -> - |

## Lower limbs and arms

| photo | detected | placed | GT Dice | seam dE00 | gradient ratio | strip/frame | gate | verdict |
|---|---|---|---|---|---|---|---|---|
| 01_forearm_small_round.jpg | yes | yes | 0.29 | 8.92 | 2.63 | 0.27 | - | hit |
| 02_limb_elongated_ulcer.jpg | yes | yes | 0.54 | 1.49 | 3.17 | 0.53 | - | hit |
| 03_lower_leg_sloughy_ulcer.jpg | yes | yes | 0.60 | 12.69 | 1.09 | 0.40 | - | hit |
| 04_lower_leg_red_ulcer.jpg | yes | yes | 0.77 | 3.15 | 2.21 | 0.39 | - | hit |
| 05_lower_leg_linear_erythema.jpg | no | no | - | - | - | - | empty mask | false negative (nothing proposed) |
| 06_lower_leg_narrow_wound.jpg | yes | yes | 0.15 | 32.46 | 2.66 | 0.36 | - | dressed the wrong region (Dice 0.15 with the marked wound) |
| 07_lower_leg_long_laceration.jpg | yes | yes | 0.86 | 29.30 | 4.76 | 0.53 | - | hit |
| 08_lower_leg_small_dark_wound.jpg | yes | yes | 0.21 | 6.34 | 1.57 | 0.17 | - | dressed the wrong region (Dice 0.21 with the marked wound) |

## Feet (a foot is not the target: the limb-width ruler assumes an arm)

| photo | detected | placed | GT Dice | seam dE00 | gradient ratio | strip/frame | gate | verdict |
|---|---|---|---|---|---|---|---|---|
| 09_toe_yellow_slough.jpg | no | no | - | - | - | - | area fraction (above ceiling) | false negative (gate rejected the wound) |
| 10_foot_dark_eschar.jpg | yes | yes | 0.33 | 0.28 | 1.29 | 0.65 | - | hit |

Gate numbers behind the misses:

- `09_toe_yellow_slough.jpg`: area 17.62%

## Healthy controls (no wound present)

| photo | detected | placed | GT Dice | seam dE00 | gradient ratio | strip/frame | gate | verdict |
|---|---|---|---|---|---|---|---|---|
| h1_healthy_foot_dark.jpg | no | no | - | - | - | - | empty mask | correct rejection |
| h2_healthy_foot_mid.jpg | no | no | - | - | - | - | empty mask | correct rejection |
| h3_healthy_foot_pale.jpg | no | no | - | - | - | - | empty mask | correct rejection |
| h4_healthy_foot_midsole.jpg | no | no | - | - | - | - | empty mask | correct rejection |

