# Licensed wound photographs: what breaks and why

Every row is the shipped pipeline, default settings, run on a photograph nobody chose for this program. Seam and gradient numbers are computed on the photograph's own pixels; these photographs are 331 px square, so the dressing is only about 40 px wide and the 1:1 judgement here is limited by the source resolution, not by the renderer.

## Lower limbs and arms

| photo | detected | placed | GT Dice | seam dE00 | gradient ratio | strip/frame | gate | verdict |
|---|---|---|---|---|---|---|---|---|
| 01_forearm_small_round.jpg | yes | yes | 0.47 | 7.68 | 2.50 | 0.35 | - | hit |
| 02_limb_elongated_ulcer.jpg | yes | yes | 0.00 | 2.93 | 2.11 | 0.19 | - | dressed the wrong region (Dice 0.00 with the marked wound) |
| 03_lower_leg_sloughy_ulcer.jpg | no | no | - | - | - | - | score threshold | false negative (nothing proposed) |
| 04_lower_leg_red_ulcer.jpg | yes | yes | 0.76 | 3.00 | 2.25 | 0.38 | - | hit |
| 05_lower_leg_linear_erythema.jpg | yes | yes | 0.07 | 4.10 | 1.47 | 0.22 | - | dressed the wrong region (Dice 0.07 with the marked wound) |
| 06_lower_leg_narrow_wound.jpg | no | no | - | - | - | - | frame contact | false negative (gate rejected the wound) |
| 07_lower_leg_long_laceration.jpg | yes | yes | 0.57 | 22.02 | 3.65 | 0.53 | - | hit |
| 08_lower_leg_small_dark_wound.jpg | no | no | - | - | - | - | frame contact | false negative (gate rejected the wound) |

Gate numbers behind the misses:

- `06_lower_leg_narrow_wound.jpg`: area 6.13%, a*+5.2, solidity 0.70, border 1%
- `08_lower_leg_small_dark_wound.jpg`: area 9.90%, a*+3.9, solidity 0.58, border 0%

## Feet (a foot is not the target: the limb-width ruler assumes an arm)

| photo | detected | placed | GT Dice | seam dE00 | gradient ratio | strip/frame | gate | verdict |
|---|---|---|---|---|---|---|---|---|
| 09_toe_yellow_slough.jpg | yes | yes | 0.20 | 2.65 | 3.04 | 0.57 | - | dressed the wrong region (Dice 0.20 with the marked wound) |
| 10_foot_dark_eschar.jpg | yes | yes | 0.36 | 0.89 | 1.29 | 0.65 | - | hit |

## FUSeg (numbers only: no pixels are redistributed)

| photo | detected | placed | GT Dice | seam dE00 | gradient ratio | strip/frame | gate | verdict |
|---|---|---|---|---|---|---|---|---|
| fuseg_1078.png | yes | yes | - | 4.47 | 1.87 | 0.24 | - | hit (detected and placed; no mask to score) |
| fuseg_1156.png | yes | yes | - | 3.14 | 2.27 | 0.22 | - | hit (detected and placed; no mask to score) |
| fuseg_1238.png | yes | yes | - | 3.72 | 2.62 | 0.26 | - | hit (detected and placed; no mask to score) |
| fuseg_1333.png | yes | yes | - | 8.16 | 1.43 | 0.25 | - | hit (detected and placed; no mask to score) |
| fuseg_1358.png | yes | yes | - | 22.70 | 2.31 | 0.18 | - | hit (detected and placed; no mask to score) |
| fuseg_1363.png | yes | yes | - | 2.50 | 2.25 | 0.19 | - | hit (detected and placed; no mask to score) |

## Healthy controls (no wound present)

| photo | detected | placed | GT Dice | seam dE00 | gradient ratio | strip/frame | gate | verdict |
|---|---|---|---|---|---|---|---|---|
| h1_healthy_foot_dark.jpg | yes | yes | - | 18.84 | 2.27 | 0.26 | - | false positive (no wound in this photo) |
| h2_healthy_foot_mid.jpg | yes | yes | - | 6.15 | 2.54 | 0.34 | - | false positive (no wound in this photo) |
| h3_healthy_foot_pale.jpg | yes | yes | - | 8.25 | 2.64 | 0.27 | - | false positive (no wound in this photo) |
| h4_healthy_foot_midsole.jpg | yes | yes | - | 18.59 | 1.55 | 0.17 | - | false positive (no wound in this photo) |

## Detection rate on random samples

| folder | sampled | detector fired | rate | rejections |
|---|---|---|---|---|
| wound_main | 120 | 93 | 78% | a* contrast 8, area fraction (below floor) 1, frame contact 18 |
| Nomal | 120 | 101 | 84% | a* contrast 5, frame contact 11, gate 1, solidity 2 |

