# Band-aid placement: variance report

Every row is one run of the same pipeline with one setting changed. Numbers are computed on the image the pipeline actually worked on, after downscaling to a long side of 1400px.

## Placement variances on the photographs

Coverage index = (3 x exposed wound + skin covered) / wound area, so leaving wound visible is penalised three times as hard as covering healthy skin. Dice here compares each variant's mask with the baseline mask on the same photo: it measures how much the setting moves the mask, not accuracy, because these photographs have no ground-truth mask.

| sample                | variant        | coverage index | wound exposed | skin over-covered | mask Dice vs baseline |
|-----------------------|----------------|----------------|---------------|-------------------|-----------------------|
| forearm_abrasion      | baseline       | 2.076          | 0.0%          | 207.6%            | 1.000                 |
| forearm_abrasion      | tight-coverage | 0.824          | 0.0%          | 82.4%             | 1.000                 |
| forearm_abrasion      | loose-coverage | 3.326          | 0.0%          | 332.6%            | 1.000                 |
| forearm_abrasion      | rotated-15     | 2.058          | 0.0%          | 205.8%            | 0.996                 |
| forearm_abrasion      | no-shadow      | 2.077          | 0.0%          | 207.7%            | 1.000                 |
| forearm_abrasion      | flat-edge      | 2.058          | 0.0%          | 205.8%            | 0.996                 |
| forearm_abrasion      | poisson        | 2.077          | 0.0%          | 207.7%            | 1.000                 |
| forearm_abrasion      | loose-mask     | 2.042          | 0.0%          | 204.2%            | 0.994                 |
| forearm_abrasion      | tight-mask     | 2.005          | 0.0%          | 200.5%            | 0.988                 |
| forearm_abrasion_day2 | baseline       | 2.021          | 0.0%          | 202.1%            | 1.000                 |
| forearm_abrasion_day2 | tight-coverage | 0.790          | 0.0%          | 79.0%             | 1.000                 |
| forearm_abrasion_day2 | loose-coverage | 1.670          | 2.8%          | 158.5%            | 1.000                 |
| forearm_abrasion_day2 | rotated-15     | 2.021          | 0.0%          | 202.1%            | 1.000                 |
| forearm_abrasion_day2 | no-shadow      | 2.021          | 0.0%          | 202.1%            | 1.000                 |
| forearm_abrasion_day2 | flat-edge      | 2.021          | 0.0%          | 202.1%            | 1.000                 |
| forearm_abrasion_day2 | poisson        | 2.021          | 0.0%          | 202.1%            | 1.000                 |
| forearm_abrasion_day2 | loose-mask     | 2.024          | 0.0%          | 202.4%            | 0.998                 |
| forearm_abrasion_day2 | tight-mask     | 2.087          | 0.0%          | 208.7%            | 0.997                 |
| forearm_scratch | baseline | 0.976 | 3.4% | 87.3% | 1.000 |
| forearm_scratch | tight-coverage | 1.139 | 0.9% | 111.2% | 0.997 |
| forearm_scratch | loose-coverage | 0.964 | 4.7% | 82.2% | 0.999 |
| forearm_scratch | rotated-15 | 1.126 | 7.2% | 91.0% | 0.996 |
| forearm_scratch | no-shadow | 0.976 | 3.5% | 87.1% | 0.998 |
| forearm_scratch | flat-edge | 0.975 | 3.4% | 87.2% | 1.000 |
| forearm_scratch | poisson | 0.975 | 3.4% | 87.3% | 1.000 |
| forearm_scratch | loose-mask | 0.978 | 3.4% | 87.6% | 0.998 |
| forearm_scratch | tight-mask | 0.966 | 3.5% | 86.1% | 0.995 |

## Detector accuracy on synthetic ground truth

The synthetic arm is drawn with a known wound mask, so these numbers are accuracy against ground truth rather than agreement.

| variant        | Dice  | IoU   | area error | coverage index | wound exposed |
|----------------|-------|-------|------------|----------------|---------------|
| baseline       | 0.932 | 0.873 | 14.5%      | 2.465          | 0.0%          |
| tight-coverage | 0.932 | 0.872 | 14.6%      | 1.056          | 0.0%          |
| loose-coverage | 0.932 | 0.873 | 14.5%      | 3.876          | 0.0%          |
| rotated-15     | 0.932 | 0.873 | 14.6%      | 2.466          | 0.0%          |
| no-shadow      | 0.932 | 0.873 | 14.5%      | 2.465          | 0.0%          |
| flat-edge      | 0.932 | 0.873 | 14.6%      | 2.464          | 0.0%          |
| poisson        | 0.932 | 0.873 | 14.5%      | 2.465          | 0.0%          |
| loose-mask     | 0.932 | 0.873 | 14.6%      | 2.465          | 0.0%          |
| tight-mask     | 0.932 | 0.873 | 14.5%      | 2.465          | 0.0%          |

## Composite realism: display scale and 1:1

Seam dE00 is the colour step across the dressing's edge, so a large value is expected here: a plaster is a different material from skin, and a value near zero would mean the patch had been tinted to skin and stopped reading as a dressing. Boundary gradient ratio compares the gradient on the edge with the gradient inside the patch, and 1.0 means no visible step. Noise sigma ratio compares the patch's grain with the arm's. None of these score the segmentation; Dice and IoU score the mask, not the composite.

| sample                | dE00 seam | gradient ratio | noise ratio | dE00 seam @1:1 | gradient ratio @1:1 | noise ratio @1:1 | native scale |
|-----------------------|-----------|----------------|-------------|----------------|---------------------|------------------|--------------|
| forearm_abrasion      | 6.82      | 1.77           | 1.57        | 6.88           | 1.74                | 1.43             | 2.44x        |
| forearm_abrasion_day2 | 10.60     | 2.52           | 1.36        | 10.93          | 2.91                | 1.13             | 2.44x        |
| forearm_scratch | 2.88 | 1.60 | 1.73 | 3.30 | 1.39 | 1.58 | 1.37x |
