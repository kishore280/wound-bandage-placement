# Band-aid placement: variance report

Every row is one run of the same pipeline with one setting changed. Numbers are computed on the image the pipeline actually worked on, after downscaling to a long side of 1400px.

## Placement variances on the photographs

Coverage index = (3 x exposed wound + skin covered) / wound area, so leaving wound visible is penalised three times as hard as covering healthy skin. Dice here compares each variant's mask with the baseline mask on the same photo: it measures how much the setting moves the mask, not accuracy, because these photographs have no ground-truth mask.

| sample                | variant        | coverage index | wound exposed | skin over-covered | mask Dice vs baseline |
|-----------------------|----------------|----------------|---------------|-------------------|-----------------------|
| forearm_abrasion      | baseline       | 2.154          | 0.0%          | 215.4%            | 1.000                 |
| forearm_abrasion      | tight-coverage | 1.263          | 0.0%          | 126.3%            | 1.000                 |
| forearm_abrasion      | loose-coverage | 3.301          | 0.0%          | 330.1%            | 1.000                 |
| forearm_abrasion      | rotated-15     | 2.149          | 0.0%          | 214.9%            | 1.000                 |
| forearm_abrasion      | no-shadow      | 2.154          | 0.0%          | 215.4%            | 1.000                 |
| forearm_abrasion      | flat-edge      | 2.154          | 0.0%          | 215.4%            | 1.000                 |
| forearm_abrasion      | poisson        | 2.154          | 0.0%          | 215.4%            | 1.000                 |
| forearm_abrasion      | loose-mask     | 2.192          | 0.0%          | 219.2%            | 0.984                 |
| forearm_abrasion      | tight-mask     | 2.155          | 0.0%          | 215.5%            | 1.000                 |
| forearm_abrasion_day2 | baseline       | 2.231          | 0.0%          | 223.1%            | 1.000                 |
| forearm_abrasion_day2 | tight-coverage | 1.331          | 0.0%          | 133.1%            | 1.000                 |
| forearm_abrasion_day2 | loose-coverage | 1.783          | 3.3%          | 168.3%            | 1.000                 |
| forearm_abrasion_day2 | rotated-15     | 2.234          | 0.0%          | 223.4%            | 0.999                 |
| forearm_abrasion_day2 | no-shadow      | 2.231          | 0.0%          | 223.1%            | 1.000                 |
| forearm_abrasion_day2 | flat-edge      | 2.231          | 0.0%          | 223.1%            | 1.000                 |
| forearm_abrasion_day2 | poisson        | 2.231          | 0.0%          | 223.1%            | 1.000                 |
| forearm_abrasion_day2 | loose-mask     | 2.137          | 0.0%          | 213.7%            | 0.988                 |
| forearm_abrasion_day2 | tight-mask     | 2.169          | 0.0%          | 216.9%            | 0.993                 |
| forearm_scratch       | baseline       | 1.019          | 3.9%          | 90.2%             | 1.000                 |
| forearm_scratch       | tight-coverage | 1.186          | 0.2%          | 118.1%            | 1.000                 |
| forearm_scratch       | loose-coverage | 1.007          | 5.3%          | 84.8%             | 0.999                 |
| forearm_scratch       | rotated-15     | 1.166          | 7.4%          | 94.3%             | 0.998                 |
| forearm_scratch       | no-shadow      | 1.017          | 3.7%          | 90.6%             | 0.998                 |
| forearm_scratch       | flat-edge      | 1.017          | 3.8%          | 90.4%             | 0.999                 |
| forearm_scratch       | poisson        | 1.016          | 3.8%          | 90.3%             | 0.999                 |
| forearm_scratch       | loose-mask     | 1.014          | 3.7%          | 90.4%             | 0.998                 |
| forearm_scratch       | tight-mask     | 1.046          | 3.8%          | 93.1%             | 0.992                 |

## Detector accuracy on synthetic ground truth

The synthetic arm is drawn with a known wound mask, so these numbers are accuracy against ground truth rather than agreement.

| variant        | Dice  | IoU   | area error | coverage index | wound exposed |
|----------------|-------|-------|------------|----------------|---------------|
| baseline       | 0.932 | 0.873 | 14.5%      | 2.634          | 0.0%          |
| tight-coverage | 0.932 | 0.873 | 14.5%      | 1.681          | 0.0%          |
| loose-coverage | 0.932 | 0.873 | 14.5%      | 3.954          | 0.0%          |
| rotated-15     | 0.932 | 0.873 | 14.5%      | 2.647          | 0.3%          |
| no-shadow      | 0.932 | 0.873 | 14.6%      | 2.633          | 0.0%          |
| flat-edge      | 0.932 | 0.873 | 14.5%      | 2.634          | 0.0%          |
| poisson        | 0.932 | 0.873 | 14.5%      | 2.634          | 0.0%          |
| loose-mask     | 0.932 | 0.873 | 14.5%      | 2.634          | 0.0%          |
| tight-mask     | 0.932 | 0.873 | 14.6%      | 2.634          | 0.0%          |

## Composite realism: display scale and 1:1

Seam dE00 is the colour step across the dressing's edge, so a large value is expected here: a plaster is a different material from skin, and a value near zero would mean the patch had been tinted to skin and stopped reading as a dressing. Boundary gradient ratio compares the gradient on the edge with the gradient inside the patch, and 1.0 means no visible step. Noise sigma ratio compares the patch's grain with the arm's. None of these score the segmentation; Dice and IoU score the mask, not the composite.

| sample                | dE00 seam | gradient ratio | noise ratio | dE00 seam @1:1 | gradient ratio @1:1 | noise ratio @1:1 | native scale |
|-----------------------|-----------|----------------|-------------|----------------|---------------------|------------------|--------------|
| forearm_abrasion      | 2.92      | 1.36           | 1.39        | 2.79           | 1.04                | 1.41             | 2.44x        |
| forearm_abrasion_day2 | 2.83      | 1.64           | 1.25        | 2.80           | 0.77                | 1.48             | 2.44x        |
| forearm_scratch       | 1.38      | 0.65           | 1.87        | 1.61           | 0.54                | 1.78             | 1.37x        |
