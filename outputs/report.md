# Band-aid placement: variance report

Every row is one run of the same pipeline with one setting changed. Numbers are computed on the image the pipeline actually worked on, after downscaling to a long side of 1400px.

Each sample's variance pass ran in its own process at the same working long side of 1400 px, because running all of them inside one process exceeded this machine's memory ceiling. The rows are otherwise one run of the same code.

## Placement variances on the photographs

Coverage index = (3 x exposed wound + skin covered) / wound area, so leaving wound visible is penalised three times as hard as covering healthy skin. Dice here compares each variant's mask with the baseline mask on the same photo: it measures how much the setting moves the mask, not accuracy, because these photographs have no ground-truth mask.

| sample           | variant        | coverage index | wound exposed | skin over-covered | mask Dice vs baseline |
|------------------|----------------|----------------|---------------|-------------------|-----------------------|
| forearm_abrasion | baseline       | 2.409          | 0.0%          | 240.9%            | 1.000                 |
| forearm_abrasion | tight-coverage | 1.048          | 0.0%          | 104.8%            | 1.000                 |
| forearm_abrasion | loose-coverage | 3.781          | 0.0%          | 378.1%            | 0.998                 |
| forearm_abrasion | rotated-15     | 2.376          | 0.0%          | 237.6%            | 0.992                 |
| forearm_abrasion | no-shadow      | 2.409          | 0.0%          | 240.9%            | 1.000                 |
| forearm_abrasion | flat-edge      | 2.255          | 0.0%          | 225.5%            | 0.977                 |
| forearm_abrasion | poisson        | 2.417          | 0.0%          | 241.7%            | 0.999                 |
| forearm_abrasion | loose-mask     | 2.226          | 0.0%          | 222.6%            | 0.959                 |
| forearm_abrasion | tight-mask     | 2.551          | 0.0%          | 255.1%            | 0.974                 |
| forearm_abrasion_day2 | baseline       | 1.967          | 0.0%          | 196.7%            | 1.000                 |
| forearm_abrasion_day2 | tight-coverage | 0.741          | 0.0%          | 74.1%             | 0.996                 |
| forearm_abrasion_day2 | loose-coverage | 3.198          | 0.0%          | 319.8%            | 1.000                 |
| forearm_abrasion_day2 | rotated-15     | 1.987          | 0.0%          | 198.7%            | 0.999                 |
| forearm_abrasion_day2 | no-shadow      | 1.954          | 0.0%          | 195.4%            | 0.996                 |
| forearm_abrasion_day2 | flat-edge      | 1.989          | 0.0%          | 198.9%            | 0.997                 |
| forearm_abrasion_day2 | poisson        | 1.981          | 0.0%          | 198.1%            | 0.998                 |
| forearm_abrasion_day2 | loose-mask     | 2.013          | 0.0%          | 201.3%            | 0.980                 |
| forearm_abrasion_day2 | tight-mask     | 1.989          | 0.0%          | 198.9%            | 0.988                 |
| forearm_laceration | baseline       | 2.062          | 0.0%          | 206.2%            | 1.000                 |
| forearm_laceration | tight-coverage | 0.954          | 0.0%          | 95.4%             | 0.982                 |
| forearm_laceration | loose-coverage | 4.566          | 0.0%          | 456.6%            | 0.982                 |
| forearm_laceration | rotated-15     | 2.223          | 1.2%          | 218.7%            | 0.982                 |
| forearm_laceration | no-shadow      | 2.062          | 0.0%          | 206.2%            | 1.000                 |
| forearm_laceration | flat-edge      | 2.094          | 0.0%          | 209.4%            | 0.996                 |
| forearm_laceration | poisson        | 3.030          | 0.0%          | 303.0%            | 0.836                 |
| forearm_laceration | loose-mask     | 2.181          | 0.0%          | 218.1%            | 0.989                 |
| forearm_laceration | tight-mask     | 3.379          | 0.0%          | 337.9%            | 0.807                 |

## Detector accuracy on synthetic ground truth

The synthetic arm is drawn with a known wound mask, so these numbers are accuracy against ground truth rather than agreement.

| variant        | Dice  | IoU   | area error | coverage index | wound exposed |
|----------------|-------|-------|------------|----------------|---------------|
| baseline       | 0.932 | 0.873 | 14.5%      | 2.465          | 0.0%          |
| tight-coverage | 0.932 | 0.873 | 14.5%      | 1.057          | 0.0%          |
| loose-coverage | 0.932 | 0.873 | 14.5%      | 3.876          | 0.0%          |
| rotated-15     | 0.932 | 0.873 | 14.5%      | 2.468          | 0.0%          |
| no-shadow      | 0.932 | 0.873 | 14.5%      | 2.465          | 0.0%          |
| flat-edge      | 0.932 | 0.873 | 14.5%      | 2.465          | 0.0%          |
| poisson        | 0.932 | 0.873 | 14.5%      | 2.465          | 0.0%          |
| loose-mask     | 0.932 | 0.873 | 14.6%      | 2.464          | 0.0%          |
| tight-mask     | 0.932 | 0.873 | 14.6%      | 2.464          | 0.0%          |

## Composite realism: display scale and 1:1

Seam dE00 is the colour step across the dressing's edge, so a large value is expected here: a plaster is a different material from skin, and a value near zero would mean the patch had been tinted to skin and stopped reading as a dressing. Boundary gradient ratio compares the gradient on the edge with the gradient inside the patch, and 1.0 means no visible step. Noise sigma ratio compares the patch's grain with the arm's. None of these score the segmentation; Dice and IoU score the mask, not the composite.

| sample           | dE00 seam | gradient ratio | noise ratio | dE00 seam @1:1 | gradient ratio @1:1 | noise ratio @1:1 | native scale |
|------------------|-----------|----------------|-------------|----------------|---------------------|------------------|--------------|
| forearm_abrasion | 5.29      | 2.00           | 1.33        | 6.83           | 2.08                | 1.16             | 2.44x        |
| forearm_abrasion_day2 | 10.88     | 2.51           | 1.36        | 11.21          | 2.90                | 1.12             | 2.44x        |
| forearm_laceration | 6.39      | 1.72           | 1.42        | 4.97           | 1.50                | 1.59             | 1.37x        |
