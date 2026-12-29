# Band-aid placement: variance report

Every row is one run of the same pipeline with one setting changed. Display scale numbers are computed on the image the pipeline writes (long side 1400px); the 1:1 columns are computed on the photograph's own pixels.

## Placement variances on the photographs

Coverage index = (3 x exposed wound + skin covered) / wound area, so leaving wound visible is penalised three times as hard as covering healthy skin. Dice here compares each variant's mask with the baseline mask on the same photo: it measures how much the setting moves the mask, not accuracy, because these photographs have no ground-truth mask.

| sample                | variant        | coverage index | wound exposed | skin over-covered | mask Dice vs baseline |
|-----------------------|----------------|----------------|---------------|-------------------|-----------------------|
| forearm_abrasion      | baseline       | 2.076          | 0.0%          | 207.6%            | 1.000                 |
| forearm_abrasion      | tight-coverage | 0.821          | 0.0%          | 82.1%             | 0.999                 |
| forearm_abrasion      | loose-coverage | 3.334          | 0.0%          | 333.4%            | 0.999                 |
| forearm_abrasion      | rotated-15     | 2.080          | 0.0%          | 208.0%            | 0.999                 |
| forearm_abrasion      | no-shadow      | 2.076          | 0.0%          | 207.6%            | 1.000                 |
| forearm_abrasion      | flat-edge      | 2.076          | 0.0%          | 207.6%            | 1.000                 |
| forearm_abrasion      | poisson        | 2.079          | 0.0%          | 207.9%            | 0.999                 |
| forearm_abrasion      | loose-mask     | 2.052          | 0.0%          | 205.2%            | 0.921                 |
| forearm_abrasion      | tight-mask     | 2.292          | 0.0%          | 229.2%            | 0.902                 |
| forearm_abrasion_day2 | baseline       | 2.071          | 0.0%          | 207.1%            | 1.000                 |
| forearm_abrasion_day2 | tight-coverage | 0.802          | 0.0%          | 80.2%             | 0.995                 |
| forearm_abrasion_day2 | loose-coverage | 3.347          | 0.0%          | 334.7%            | 0.989                 |
| forearm_abrasion_day2 | rotated-15     | 2.090          | 0.0%          | 209.0%            | 0.997                 |
| forearm_abrasion_day2 | no-shadow      | 2.043          | 0.0%          | 204.3%            | 0.996                 |
| forearm_abrasion_day2 | flat-edge      | 2.047          | 0.0%          | 204.7%            | 0.995                 |
| forearm_abrasion_day2 | poisson        | 2.071          | 0.0%          | 207.1%            | 1.000                 |
| forearm_abrasion_day2 | loose-mask     | 2.148          | 0.0%          | 214.8%            | 0.985                 |
| forearm_abrasion_day2 | tight-mask     | 2.178          | 0.0%          | 217.8%            | 0.883                 |
| forearm_scratch       | baseline       | 2.252          | 0.0%          | 225.2%            | 1.000                 |
| forearm_scratch       | tight-coverage | 0.975          | 0.0%          | 97.5%             | 1.000                 |
| forearm_scratch       | loose-coverage | 3.528          | 0.0%          | 352.8%            | 1.000                 |
| forearm_scratch       | rotated-15     | 2.252          | 0.0%          | 225.2%            | 1.000                 |
| forearm_scratch       | no-shadow      | 2.252          | 0.0%          | 225.2%            | 1.000                 |
| forearm_scratch       | flat-edge      | 2.254          | 0.0%          | 225.4%            | 1.000                 |
| forearm_scratch       | poisson        | 2.252          | 0.0%          | 225.2%            | 1.000                 |
| forearm_scratch       | loose-mask     | 3.484          | 0.0%          | 348.4%            | 0.000                 |
| forearm_scratch       | tight-mask     | 2.331          | 0.0%          | 233.1%            | 0.585                 |
| forearm_laceration    | baseline       | 2.713          | 3.0%          | 262.3%            | 1.000                 |
| forearm_laceration    | tight-coverage | 1.387          | 0.0%          | 138.7%            | 0.986                 |
| forearm_laceration    | loose-coverage | 1.837          | 2.8%          | 175.3%            | 0.966                 |
| forearm_laceration    | rotated-15     | 1.257          | 2.6%          | 118.0%            | 0.978                 |
| forearm_laceration    | no-shadow      | 2.783          | 4.7%          | 264.3%            | 0.979                 |
| forearm_laceration    | flat-edge      | 1.865          | 2.7%          | 178.5%            | 0.966                 |
| forearm_laceration    | poisson        | 2.713          | 3.0%          | 262.3%            | 1.000                 |
| forearm_laceration    | loose-mask     | 1.650          | 5.3%          | 149.1%            | 0.931                 |
| forearm_laceration    | tight-mask     | 2.303          | 1.2%          | 226.7%            | 0.897                 |

## Detector accuracy on synthetic ground truth

The synthetic arm is drawn with a known wound mask, so these numbers are accuracy against ground truth rather than agreement.

| variant        | Dice  | IoU   | area error | coverage index | wound exposed |
|----------------|-------|-------|------------|----------------|---------------|
| baseline       | 0.932 | 0.873 | 14.6%      | 2.465          | 0.0%          |
| tight-coverage | 0.932 | 0.873 | 14.5%      | 1.058          | 0.0%          |
| loose-coverage | 0.932 | 0.873 | 14.5%      | 3.878          | 0.0%          |
| rotated-15     | 0.932 | 0.873 | 14.5%      | 2.470          | 0.0%          |
| no-shadow      | 0.932 | 0.872 | 14.6%      | 2.464          | 0.0%          |
| flat-edge      | 0.932 | 0.873 | 14.5%      | 2.466          | 0.0%          |
| poisson        | 0.932 | 0.873 | 14.6%      | 2.465          | 0.0%          |
| loose-mask     | 0.911 | 0.837 | 19.4%      | 2.416          | 0.0%          |
| tight-mask     | 0.955 | 0.913 | 9.5%       | 2.447          | 0.0%          |

## Composite realism: display scale and 1:1

The first three columns are measured on the 1400px image the pipeline writes; the last four on the photograph's own pixels, which is where a composite is actually judged. At 1:1 both numbers look worse, and that is the honest reading: at display size a missing weave and a soft seam average away. Seam dE00 is the colour step across the dressing's edge, so a large value is expected and correct: a plaster is a different material from skin, and a value near zero would mean the patch had been tinted to skin. Boundary gradient ratio compares the edge's gradient with the patch interior; 1.0 means no visible step. Noise sigma ratio compares grain on the smooth part of the patch with the arm's. None of these score the segmentation: Dice and IoU score the mask, not the composite.

| sample                | dE00 seam | gradient ratio | noise ratio | dE00 seam @1:1 | gradient ratio @1:1 | noise ratio @1:1 | native scale |
|-----------------------|-----------|----------------|-------------|----------------|---------------------|------------------|--------------|
| forearm_abrasion      | 2.89      | 1.92           | 1.39        | 3.07           | 1.74                | 1.40             | 1.71x        |
| forearm_abrasion_day2 | 6.17      | 2.35           | 1.53        | 6.59           | 2.15                | 1.64             | 1.71x        |
| forearm_laceration    | 0.84      | 1.81           | 1.78        | 0.11           | 1.53                | 1.81             | 1.37x        |
| forearm_scratch       | 0.35      | 1.92           | 1.37        | 0.49           | 1.42                | 1.29             | 1.37x        |
