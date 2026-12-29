# Open-vocabulary wound detection: what was tried and what it measured

Research branch of the assignment. Nothing here is part of the shipped pipeline,
nothing here is imported by `src/`, and CI does not run it. It exists so the
numbers in this report can be reproduced and argued with.

Question: can a CPU-only, permissively licensed, open-vocabulary model find the
wounds the clinical U-Net (WoundVision V6) misses on ordinary phone photos,
without buying that sensitivity with a false positive on clean skin?

Short answer: not on this hardware, and not with the weights that are actually
downloadable. The measured best is one extra wound in 120, at the cost of a
153 MB dependency and about 0.6 s per photo. The details, and the three models
that failed differently, are below.

## Hardware

The box this was measured on: 2 GB RAM total, one CPU, no GPU, onnxruntime CPU
1.23.2, no torch. That ceiling is part of the result: the strongest zero-shot
detector available does not fit in it at all.

## What was tried

### 1. GroundingDINO-tiny + promptable segmenter

`onnx-community/grounding-dino-tiny-ONNX`, licence Apache-2.0 on the model card,
204 MB quantised, single ONNX with `pixel_values [1,3,800,800]` and BERT text
inputs, outputs 900 queries.

- the `model_int8.onnx` export does not load at all on this runtime:
  `ConvInteger(10)` has no CPU kernel here. The `model_uint8.onnx` export loads.
- the uint8 export loads at 375 MB RSS and then **is OOM-killed on every
  inference**, including with the CPU memory arena disabled and one thread. Its
  fixed 800x800 input is not reducible without re-exporting the graph, which
  needs torch.
- so the brief's first-choice route is not testable on a 2 GB CPU box. It needs
  roughly 3-4 GB. This is a hardware finding, not a judgement of the model.

SAM/SlimSAM was prepared for the boundary step (`Xenova/slimsam-77-uniform`,
Apache-2.0, 14 MB quantised encoder+decoder) and never became the bottleneck: the
missing piece is detection, not boundary quality, and the existing GrabCut
refinement already turns a verified box into a usable mask.

### 2. OWLv2 and OWL-ViT as the zero-shot detector instead

- `Xenova/owlv2-base-patch16-ensemble` (155 MB quantised): positional embeddings
  are baked at 960x960, so the input cannot be reduced; it runs at **1.5 GB peak**
  and is killed on the second image in the same process. More importantly it does
  not separate wounds from skin: a **clean palm scores 0.43 for "a photo of a
  wound", higher than the 0.35 of a bloodied hand**. No detector is worth a
  memory workaround if the score is not discriminative.
- `Xenova/owlvit-base-patch32` (155 MB, 768x768, 0.6 s/image): scores 0.02-0.15
  across the board; a clean dark hand (0.152) outscores most wound photographs.

Both of those model cards declare no licence field (the upstream Google weights
are Apache-2.0), which is a second reason not to ship them.

### 3. CLIP as the open-vocabulary part (ViT-B/32, MIT, 153 MB, 224px)

Three tests, from easiest to hardest.

**Given the box, can CLIP tell a wound from skin?** On the licensed set, each
photo's ground-truth wound box against five random skin boxes of the same size:
AUC 0.845 over 10 wound and 40 skin crops; wound crops 0.775-0.983, skin crops up
to 0.986 in the worst photo. So the ranking works, but the margin is not large.

**Can CLIP find the box on its own?** A coarse-to-fine window search over the
frame, best-window injury margin:

| photo | what it shows | best margin |
|---|---|---|
| `b01_bandaid_forearm` | dressing already on the skin | 0.92 |
| `b02_bandaid_arm_bw` | dressing already on the skin | 0.93 |
| `w07_knee_scrape` | bare knee, no wound | 0.99 |
| `c01_hand_dark` | clean hand | 0.54 |
| `w06_finger_blood` | a drop of blood on a fingertip | 1.34 |

A band-aid and a knee outscore real wounds, so CLIP alone is not a detector. That
is the answer to "text prompt plus promptable segmenter" on this box.

**As a verifier on proposals the colour detector already produces?** This is the
one route that measured cleanly. The colour detector is a high-recall, low
precision proposal generator (it fires on 78% of wound photos and 84% of healthy
feet); CLIP scores each proposal's crop; the union rule is "V6 accepted, or a
colour proposal whose CLIP margin is at least 0.5".

## The numbers

Same images, same settings, only the decision rule differs.

**27 casual web photos** (`samples/web`, corrected reading: 11 with a visible
wound, 6 clean arms, 5 already dressed, 5 with no visible wound):

| rule | dressed on the wound | clean arms fired | already dressed fired | no visible wound fired |
|---|---|---|---|---|
| V6 alone (reproduced) | 5 of 11 | 0 of 6 | 0 of 5 | 0 of 5 |
| CLIP-verified colour proposals, alone | 1 of 11 | 0 of 6 | 0 of 5 | 0 of 5 |
| V6 or CLIP proposal (margin >= 0.5) | 6 of 11 | 0 of 6 | 0 of 5 | 0 of 5 |

The one gain is `w06_finger_blood` (margin 0.74), a drop of blood the V6 model
returns 0.066 probability on at any scale.

**Licensed set** (10 wound photographs with masks, 4 healthy controls):
V6 alone 9/10 placed on the marked wound, 0/4 healthy; the union rule is
identical, 9/10 and 0/4. CLIP adds nothing where the clinical model already works.

**240-image sample** (120 `wound_main` + 120 `Nomal`, seed 0, the same files the
committed report uses):

| rule | wound photos fired | healthy feet fired |
|---|---|---|
| V6 alone (reproduced) | 105 / 120 (88%) | 1 / 120 (1%) |
| CLIP proposals alone, margin >= 0.5 | 38 / 120 (32%) | 0 / 120 |
| V6 or CLIP >= 0.5 | 106 / 120 (89%) | 1 / 120 (1%) |
| V6 or CLIP >= 0.3 | 109 / 120 (91%) | 4 / 120 (3%) |

The threshold matters more than the model: 0.3 buys three more wound photos and
costs three false positives on healthy feet. 0.5 is the only setting that keeps
the clean-arm result intact, and it buys one wound photo in 120.

Caveat: 0.5 was chosen after looking at the licensed and web results, so the
+1/120 is optimistic rather than a held-out estimate.

## Approaches 2 and 3 from the brief

**A different pretrained wound model (WSNET / WoundAmbit).** Neither ships usable
weights:

- `github.com/subbareddy248/WSNET` is MIT and contains training scripts
  (`Code/Linknet_sota.py` and friends) plus a link to the WOUNDSEG dataset. No
  trained weights are published, and WOUNDSEG is the same 2,686-image deposit
  (`hsj38fwnvr`) that `samples/licensed` is drawn from, so training on it and
  testing on that set would be train-on-test leakage.
- `github.com/VanessaBorst/woundambit` is MIT **for code only**: its LICENCE.txt
  excludes trained models and data explicitly, and the repo ships no wound
  weights (the README only explains how to fetch ImageNet backbones). Its
  architectures (FUSegNet, TransNeXt, InternImage) are torch and GPU-oriented.

Both would also be trained on clinical ulcer photography, which is the appearance
gap that already costs V6 four misses out of eleven.

**A combination.** Measured above; it is the only route with a positive number,
and the number is small.

## What I would ship

Nothing to `src/`. The union rule costs a 153 MB model and about 0.6 s per photo
for one extra wound in 120 and one extra in 11, with specificity unchanged. That
does not fix "5 of 11", and a detector that is right 89% instead of 88% of the
time on a set the clinical model already handles is not worth a new dependency in
a submission.

What would actually move it, in order:

1. **Tap-to-seed.** The user taps the wound; the model finds the boundary. It
   removes the whole failure mode, needs no new model, and is already proposed to
   the user.
2. **A detector trained on casual injury photographs** rather than clinical ulcer
   beds. The appearance gap has now been measured three ways (native-resolution
   crops, finer tiling, and CLIP scores), and it is a data problem.
3. **GroundingDINO-tiny + SAM 2 on a GPU (>= 4 GB).** The standard answer for
   arbitrary photographs, and the one thing here that is a hardware limit rather
   than a model limit.

## Reproducing

```bash
pip install numpy opencv-python-headless onnxruntime tokenizers
python measure.py --folder samples/web --out /tmp/web.json          # proposals + verifiers
python measure.py --folder samples/licensed --masks samples/licensed/masks --out /tmp/lic.json
python sweep240.py --deposit <unzipped deposit> --out /tmp/sweep.json
python sweep240.py --deposit <unzipped deposit> --clip --start 0 --stop 60 --out /tmp/a.json
python clip_window.py --folder samples/web --out /tmp/windows.json  # CLIP as a detector
```

Weights (downloaded on first use, not redistributed here), from
`Xenova/clip-vit-base-patch32`, licence MIT per its model card:

| file | sha256 |
|---|---|
| `onnx/vision_model_quantized.onnx` | `583fd1110a514667812fee7d684952aaf82a99b959760c8d7dca7e0ab9839299` |
| `onnx/text_model_quantized.onnx` | `73baab855d406190da9faa498cfedf65f15cf309f4cc7385b7b032e6d08e5c3a` |
| `tokenizer.json` | `f7f3b7af117d467b58374797691a6438d3e6b9e9cef800dfd5dced7f697a90cd` |

The 240-image sample is drawn with `numpy.random.default_rng(0)` from the sorted
`wound_main/` and `Nomal/` listings, the same way `bandage licensed
--sweep-folder` draws it, so the counts are comparable with
`outputs/licensed_report.md`.
