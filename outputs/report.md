# Band-aid placement: variance report

Every row is one run of the same pipeline with one setting changed. Numbers are computed on the image the pipeline actually worked on, after downscaling to a long side of 1000px.

## Placement variances on the photographs

Coverage index = (3 x exposed wound + skin covered) / wound area, so leaving wound visible is penalised three times as hard as covering healthy skin. Dice here compares each variant's mask with the baseline mask on the same photo: it measures how much the setting moves the mask, not accuracy, because these photographs have no ground-truth mask.

| sample                | variant        | coverage index | wound exposed | skin over-covered | mask Dice vs baseline |
|-----------------------|----------------|----------------|---------------|-------------------|-----------------------|
| forearm_abrasion      | baseline       | 2.324          | 0.0%          | 232.4%            | 1.000                 |
| forearm_abrasion      | tight-coverage | 0.990          | 0.0%          | 99.0%             | 0.999                 |
| forearm_abrasion      | loose-coverage | 3.643          | 0.0%          | 364.3%            | 0.999                 |
| forearm_abrasion      | rotated-15     | 2.318          | 0.0%          | 231.8%            | 0.999                 |
| forearm_abrasion      | no-shadow      | 2.319          | 0.0%          | 231.9%            | 0.999                 |
| forearm_abrasion      | flat-edge      | 2.318          | 0.0%          | 231.8%            | 0.999                 |
| forearm_abrasion      | poisson        | 2.318          | 0.0%          | 231.8%            | 0.999                 |
| forearm_abrasion      | loose-mask     | 2.127          | 0.0%          | 212.7%            | 0.928                 |
| forearm_abrasion      | tight-mask     | 2.311          | 0.0%          | 231.1%            | 0.870                 |
| forearm_abrasion_day2 | baseline       | 2.100          | 0.0%          | 210.0%            | 1.000                 |
| forearm_abrasion_day2 | tight-coverage | 0.836          | 0.0%          | 83.6%             | 0.999                 |
| forearm_abrasion_day2 | loose-coverage | 3.352          | 0.0%          | 335.2%            | 0.999                 |
| forearm_abrasion_day2 | rotated-15     | 2.099          | 0.0%          | 209.9%            | 1.000                 |
| forearm_abrasion_day2 | no-shadow      | 2.100          | 0.0%          | 210.0%            | 1.000                 |
| forearm_abrasion_day2 | flat-edge      | 2.143          | 0.0%          | 214.3%            | 0.991                 |
| forearm_abrasion_day2 | poisson        | 2.101          | 0.0%          | 210.1%            | 1.000                 |
| forearm_abrasion_day2 | loose-mask     | 2.013          | 0.0%          | 201.3%            | 0.936                 |
| forearm_abrasion_day2 | tight-mask     | 2.223          | 0.0%          | 222.3%            | 0.951                 |
| forearm_laceration    | baseline       | 2.817          | 4.7%          | 267.5%            | 1.000                 |
| forearm_laceration    | tight-coverage | 1.334          | 0.0%          | 133.4%            | 0.909                 |
| forearm_laceration    | loose-coverage | 2.810          | 4.8%          | 266.5%            | 1.000                 |
| forearm_laceration    | rotated-15     | 2.825          | 0.0%          | 282.5%            | 0.972                 |
| forearm_laceration    | no-shadow      | 2.829          | 0.0%          | 282.9%            | 0.971                 |
| forearm_laceration    | flat-edge      | 2.812          | 5.0%          | 266.3%            | 0.995                 |
| forearm_laceration    | poisson        | 2.830          | 0.0%          | 283.0%            | 0.971                 |
| forearm_laceration    | loose-mask     | 2.258          | 2.1%          | 219.3%            | 0.928                 |
| forearm_laceration    | tight-mask     | 3.655          | 0.0%          | 365.5%            | 0.874                 |
| forearm_scratch       | baseline       | 2.437          | 0.0%          | 243.7%            | 1.000                 |
| forearm_scratch       | tight-coverage | 1.106          | 0.0%          | 110.6%            | 1.000                 |
| forearm_scratch       | loose-coverage | 4.426          | 0.0%          | 442.6%            | 1.000                 |
| forearm_scratch       | rotated-15     | 2.445          | 0.2%          | 243.7%            | 1.000                 |
| forearm_scratch       | no-shadow      | 2.435          | 0.0%          | 243.5%            | 1.000                 |
| forearm_scratch       | flat-edge      | 2.435          | 0.0%          | 243.5%            | 1.000                 |
| forearm_scratch       | poisson        | 2.435          | 0.0%          | 243.5%            | 1.000                 |
| forearm_scratch       | loose-mask     | 2.711          | 0.0%          | 271.1%            | 0.933                 |
| forearm_scratch       | tight-mask     | 3.368          | 0.0%          | 336.8%            | 0.000                 |

## Detector accuracy on synthetic ground truth

The synthetic arm is drawn with a known wound mask, so these numbers are accuracy against ground truth rather than agreement.

| variant        | Dice  | IoU   | area error | coverage index | wound exposed |
|----------------|-------|-------|------------|----------------|---------------|
| baseline       | 0.932 | 0.873 | 14.5%      | 2.478          | 0.0%          |
| tight-coverage | 0.932 | 0.873 | 14.6%      | 1.064          | 0.0%          |
| loose-coverage | 0.932 | 0.873 | 14.5%      | 3.896          | 0.0%          |
| rotated-15     | 0.932 | 0.873 | 14.5%      | 2.482          | 0.0%          |
| no-shadow      | 0.932 | 0.873 | 14.5%      | 2.478          | 0.0%          |
| flat-edge      | 0.932 | 0.873 | 14.5%      | 2.478          | 0.0%          |
| poisson        | 0.932 | 0.873 | 14.6%      | 2.477          | 0.0%          |
| loose-mask     | 0.911 | 0.837 | 19.4%      | 2.428          | 0.0%          |
| tight-mask     | 0.955 | 0.913 | 9.5%       | 2.459          | 0.0%          |

## Composite realism, baseline run

Seam dE00 is the colour step across the dressing's edge, so a large value is expected here: a plaster is a different material from skin, and a value near zero would mean the patch had been tinted to skin and stopped reading as a dressing. Boundary gradient ratio compares the gradient on the edge with the gradient inside the patch, and 1.0 means no visible step. Noise sigma ratio compares the patch's grain with the arm's. None of these score the segmentation; Dice and IoU score the mask, not the composite.

| sample                | seam dE00 | boundary gradient ratio | noise sigma ratio |
|-----------------------|-----------|-------------------------|-------------------|
| forearm_abrasion      | 2.17      | 4.24                    | 1.37              |
| forearm_abrasion_day2 | 6.45      | 5.09                    | 1.48              |
| forearm_laceration    | 1.58      | 5.37                    | 1.72              |
| forearm_scratch       | 1.83      | 3.38                    | 1.32              |
