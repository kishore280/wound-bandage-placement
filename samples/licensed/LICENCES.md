# Licensed wound photographs used as a test set

These photographs are here to be run through the pipeline, not to make it look
good. They were not chosen from our own samples, they were not chosen for a
result, and every failure they produce is kept in `outputs/licensed_report.md`.

## Source and licence

All ten wound photographs and the four healthy controls come from one deposit:

> Islam, Md Masudul (2026), "Lower Limb and Feet Wound Image Dataset for Medical
> Analysis", Mendeley Data, V3, doi: 10.17632/hsj38fwnvr.3
> Licence: CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/)

Dataset page: https://data.mendeley.com/datasets/hsj38fwnvr/3
Downloaded: 29 December 2026, from the dataset's own zip endpoint
(`https://data.mendeley.com/public-api/zip/hsj38fwnvr/download/3`), 143 MB.

The deposit contains 2,686 wound images with binary masks (`wound_main`,
`wound_mask`) and 2,757 healthy-foot images (`Nomal`). Wound images are 331x331
JPEG; masks are 224x224 to 331x331, so each mask is resized to the photograph's
own size with nearest-neighbour before it is compared.

Attribution, per image, all CC BY 4.0, all from the deposit above:

| file | deposit file | what it shows |
|---|---|---|
| `01_forearm_small_round.jpg` | `wound_main/wound_main-2406.jpg` | small round wound on a forearm, medium-dark skin, tight crop, soft indoor light |
| `02_limb_elongated_ulcer.jpg` | `wound_main/wound_main-0581.jpg` | elongated ulcer, pale skin, measuring card in frame |
| `03_lower_leg_sloughy_ulcer.jpg` | `wound_main/wound_main-1853.jpg` | large sloughy ulcer on a lower leg, dark skin, bright daylight |
| `04_lower_leg_red_ulcer.jpg` | `wound_main/wound_main-1830.jpg` | large red ulcer on a lower leg, medium skin, clinic light |
| `05_lower_leg_linear_erythema.jpg` | `wound_main/wound_main-2307.jpg` | long linear wound with surrounding erythema, pale skin, dark background |
| `06_lower_leg_narrow_wound.jpg` | `wound_main/wound_main-0414.jpg` | long narrow wound with slough, dark skin, limb fills the frame |
| `07_lower_leg_long_laceration.jpg` | `wound_main/wound_main-0357.jpg` | long thin red laceration, pale skin |
| `08_lower_leg_small_dark_wound.jpg` | `wound_main/wound_main-0991.jpg` | small dark wound, medium skin, wide framing with a swab |
| `09_toe_yellow_slough.jpg` | `wound_main/wound_main-1901.jpg` | toe with yellow slough, dark skin (a foot, not the target anatomy) |
| `10_foot_dark_eschar.jpg` | `wound_main/wound_main-2679.jpg` | foot with a dark eschar, dark skin (a foot, not the target anatomy) |
| `h1_healthy_foot_dark.jpg` | `Nomal/Male_Normal-1652.jpg` | healthy foot, dark skin, no wound |
| `h2_healthy_foot_mid.jpg` | `Nomal/Male_Normal-1309.jpg` | healthy foot, medium skin, no wound |
| `h3_healthy_foot_pale.jpg` | `Nomal/Female_normal-728.jpg` | healthy foot, pale skin, no wound |
| `h4_healthy_foot_midsole.jpg` | `Nomal/Male_Normal-0088.jpg` | healthy sole, medium skin, no wound |

Masks for the ten wound photographs are in `masks/` under the same names, taken
from `wound_mask/wound_mask-<n>.jpg`. The masks mark wound plus peri-wound
tissue, as the deposit's documentation states, so a Dice here is against that
combined region, not against the wound bed alone.

## Upstream provenance, and why it matters

The deposit's own accompanying paper (Data in Brief 66:112730, 2026;
PMC13090948) says the clinical wound images and masks were themselves obtained
from a public repository, `huggingface.co/datasets/subbareddyoota/wseg_dataset`,
described there as MIT. That mirror is currently labelled **CC BY-NC 4.0** on
Hugging Face. The Mendeley deposit is labelled CC BY 4.0.

So the same pixels carry two different licences depending on which copy is read.
The permissive reading is the deposit's (CC BY 4.0, attribution given above); the
conservative reading is non-commercial. This is a personal take-home submission
and not a commercial use, so the photographs are included; anyone reusing them
commercially should treat them as CC BY-NC 4.0 until the upstream status is
settled with the authors. That is a fact about the data, not a licence we can
grant.

## What is deliberately not included

- **FUSeg** (`github.com/uwm-bigdata/wound-segmentation`) carries no licence file;
  its README says the data is shared "with their permission" from the AZH clinic,
  which is not a licence anyone can record. Six FUSeg test images were run
  locally and their numbers are in `outputs/licensed_report.md` with file names,
  but **no FUSeg pixels are committed here**.
- **Medetec** images are CC BY-NC 4.0 and are not used at all.

## The segmentation model

The default detector is a pretrained ONNX model. Its weights are **not** in this
repository: they are downloaded on first use and checked against a pinned hash.

| what | value |
|---|---|
| artifact | `woundvision_v6_stage1_wound.onnx` |
| size | 57,317,798 bytes |
| SHA-256 | `e4f80670907a62e6fec67802483090e4c9b9a9e6f5996c993239d0fe6de9af09` |
| source | https://huggingface.co/salmanid/woundvision-ai |
| licence | **MIT**, declared in the model card (`license: mit`) |
| model | U-Net, ResNet18 encoder, 320x320 input, binary wound segmentation |

**Provenance of the training data, which the weight licence does not cover.** The
model card lists the V6 stage-1 training set as LUTSeg (CC BY 4.0), the FUSeg 2021
and DFUC 2022 cohorts, and a healthy-skin negative set (`rupeshsah/wound`,
Apache 2.0). The model card itself describes the FUSeg/DFUC cohorts as intended
for research and non-commercial demo use. The weights are MIT; the pixels they
were fitted to are not all permissively licensed. Nothing here redistributes those
pixels, and this is a personal take-home submission rather than a commercial use,
but anyone shipping this model commercially should treat that provenance as an
open question.

The same repository publishes `woundvision_v5_augmented.onnx`, described on the
card as trained on CC BY 4.0 data only. It is the clean-provenance alternative and
it was measured on this project's test set; it scored worse than V6 (see
`outputs/licensed_report.md`). V6 is the default for that reason, not because its
provenance is cleaner, because it is not.

The earlier classical detector and the numbers it produced are still in the tree
behind `--detector color`, and its failures are recorded in
`outputs/licensed_report.md` as the "before" row of the comparison.
