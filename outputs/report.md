# Band-aid placement: variance report

Every row is one run of the same pipeline with one setting changed. Numbers are computed on the image the pipeline actually worked on, after downscaling to a long side of 1000px.

## Placement variances on the photographs

Coverage index = (3 x exposed wound + skin covered) / wound area, so leaving wound visible is penalised three times as hard as covering healthy skin. Dice here compares each variant's mask with the baseline mask on the same photo: it measures how much the setting moves the mask, not accuracy, because these photographs have no ground-truth mask.

| sample                | variant        | coverage index | wound exposed | skin over-covered | mask Dice vs baseline |
|-----------------------|----------------|----------------|---------------|-------------------|-----------------------|
| forearm_abrasion      | baseline       | 2.312          | 0.0%          | 231.2%            | 1.000                 |
| forearm_abrasion      | tight-coverage | 0.983          | 0.0%          | 98.3%             | 0.999                 |
| forearm_abrasion      | loose-coverage | 3.625          | 0.0%          | 362.5%            | 0.999                 |
| forearm_abrasion      | rotated-15     | 2.306          | 0.0%          | 230.6%            | 0.999                 |
| forearm_abrasion      | no-shadow      | 2.307          | 0.0%          | 230.7%            | 0.999                 |
| forearm_abrasion      | flat-edge      | 2.305          | 0.0%          | 230.5%            | 0.999                 |
| forearm_abrasion      | poisson        | 2.305          | 0.0%          | 230.5%            | 0.999                 |
| forearm_abrasion      | loose-mask     | 2.115          | 0.0%          | 211.5%            | 0.928                 |
| forearm_abrasion      | tight-mask     | 2.299          | 0.0%          | 229.9%            | 0.870                 |
| forearm_abrasion_day2 | baseline       | 2.089          | 0.0%          | 208.9%            | 1.000                 |
| forearm_abrasion_day2 | tight-coverage | 0.830          | 0.0%          | 83.0%             | 0.999                 |
| forearm_abrasion_day2 | loose-coverage | 3.337          | 0.0%          | 333.7%            | 0.999                 |
| forearm_abrasion_day2 | rotated-15     | 2.087          | 0.0%          | 208.7%            | 1.000                 |
| forearm_abrasion_day2 | no-shadow      | 2.089          | 0.0%          | 208.9%            | 1.000                 |
| forearm_abrasion_day2 | flat-edge      | 2.131          | 0.0%          | 213.1%            | 0.991                 |
| forearm_abrasion_day2 | poisson        | 2.089          | 0.0%          | 208.9%            | 1.000                 |
| forearm_abrasion_day2 | loose-mask     | 2.002          | 0.0%          | 200.2%            | 0.936                 |
| forearm_abrasion_day2 | tight-mask     | 2.211          | 0.0%          | 221.1%            | 0.951                 |
| forearm_laceration    | baseline       | 2.810          | 4.9%          | 266.1%            | 1.000                 |
| forearm_laceration    | tight-coverage | 1.324          | 0.0%          | 132.4%            | 0.909                 |
| forearm_laceration    | loose-coverage | 2.803          | 5.1%          | 265.1%            | 1.000                 |
| forearm_laceration    | rotated-15     | 1.393          | 2.6%          | 131.5%            | 0.972                 |
| forearm_laceration    | no-shadow      | 2.072          | 2.9%          | 198.5%            | 0.971                 |
| forearm_laceration    | flat-edge      | 2.805          | 5.2%          | 264.9%            | 0.995                 |
| forearm_laceration    | poisson        | 2.072          | 2.9%          | 198.5%            | 0.971                 |
| forearm_laceration    | loose-mask     | 1.744          | 7.4%          | 152.2%            | 0.928                 |
| forearm_laceration    | tight-mask     | 2.604          | 0.3%          | 259.6%            | 0.874                 |
| forearm_scratch       | baseline       | 2.426          | 0.0%          | 242.6%            | 1.000                 |
| forearm_scratch       | tight-coverage | 1.100          | 0.0%          | 110.0%            | 1.000                 |
| forearm_scratch       | loose-coverage | 4.405          | 0.0%          | 440.5%            | 1.000                 |
| forearm_scratch       | rotated-15     | 2.434          | 0.2%          | 242.7%            | 1.000                 |
| forearm_scratch       | no-shadow      | 2.424          | 0.0%          | 242.4%            | 1.000                 |
| forearm_scratch       | flat-edge      | 2.425          | 0.0%          | 242.5%            | 1.000                 |
| forearm_scratch       | poisson        | 2.424          | 0.0%          | 242.4%            | 1.000                 |
| forearm_scratch       | loose-mask     | 2.697          | 0.0%          | 269.7%            | 0.933                 |
| forearm_scratch       | tight-mask     | 3.353          | 0.0%          | 335.3%            | 0.000                 |

## Detector accuracy on synthetic ground truth

The synthetic arm is drawn with a known wound mask, so these numbers are accuracy against ground truth rather than agreement.

| variant        | Dice  | IoU   | area error | coverage index | wound exposed |
|----------------|-------|-------|------------|----------------|---------------|
| baseline       | 0.932 | 0.873 | 14.5%      | 2.466          | 0.0%          |
| tight-coverage | 0.932 | 0.873 | 14.6%      | 1.058          | 0.0%          |
| loose-coverage | 0.932 | 0.873 | 14.5%      | 3.879          | 0.0%          |
| rotated-15     | 0.932 | 0.873 | 14.5%      | 2.470          | 0.0%          |
| no-shadow      | 0.932 | 0.873 | 14.5%      | 2.466          | 0.0%          |
| flat-edge      | 0.932 | 0.873 | 14.5%      | 2.466          | 0.0%          |
| poisson        | 0.932 | 0.873 | 14.6%      | 2.465          | 0.0%          |
| loose-mask     | 0.911 | 0.837 | 19.4%      | 2.416          | 0.0%          |
| tight-mask     | 0.955 | 0.913 | 9.5%       | 2.447          | 0.0%          |

## Composite realism, baseline run

Seam dE00 is the colour step across the dressing's edge, so a large value is expected here: a plaster is a different material from skin, and a value near zero would mean the patch had been tinted to skin and stopped reading as a dressing. Boundary gradient ratio compares the gradient on the edge with the gradient inside the patch, and 1.0 means no visible step. Noise sigma ratio compares the patch's grain with the arm's. None of these score the segmentation; Dice and IoU score the mask, not the composite.

| sample                | seam dE00 | boundary gradient ratio | noise sigma ratio |
|-----------------------|-----------|-------------------------|-------------------|
| forearm_abrasion      | 3.75      | 4.08                    | 1.36              |
| forearm_abrasion_day2 | 7.56      | 4.81                    | 1.49              |
| forearm_laceration    | 3.47      | 4.62                    | 1.67              |
| forearm_scratch       | 2.62      | 3.43                    | 1.30              |
