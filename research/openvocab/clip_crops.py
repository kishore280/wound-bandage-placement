"""Does CLIP separate a wound crop from a skin crop? Measured on the licensed set.

For every licensed photo with a ground-truth mask, the wound's bounding box is one
crop and five random boxes of the same size (clear of the mask) are the others.
Each crop is scored against a fixed prompt set; the wound score is the summed
probability of the injury prompts. If a CLIP-based verifier is going to be worth
anything, the wound crop has to outscore the skin crops.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

MODELS = "/workspace/models"
MEAN = np.array([0.48145466, 0.4578275, 0.40821073], np.float32)
STD = np.array([0.26862954, 0.26130258, 0.27577711], np.float32)

INJURY = [
    "a photo of a wound",
    "a photo of a cut",
    "a photo of an abrasion",
    "a photo of a scrape",
    "a photo of blood",
    "a photo of a burn",
]
NOT_INJURY = [
    "a photo of intact skin",
    "a photo of a clean arm",
    "a photo of a hand",
    "a photo of a band-aid",
    "a photo of a fabric",
]


def sessions():
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.log_severity_level = 3
    vision = ort.InferenceSession(f"{MODELS}/clip_vision.onnx", sess_options=options,
                                  providers=["CPUExecutionProvider"])
    text = ort.InferenceSession(f"{MODELS}/clip_text.onnx", sess_options=options,
                                providers=["CPUExecutionProvider"])
    return vision, text


def text_embeddings(text_session, tokenizer, prompts):
    encodings = [tokenizer.encode(p) for p in prompts]
    length = max(len(e.ids) for e in encodings)
    ids = np.zeros((len(prompts), length), np.int64)
    for row, encoding in enumerate(encodings):
        ids[row, : len(encoding.ids)] = encoding.ids
    embeds = text_session.run(None, {"input_ids": ids})[0]
    return embeds / np.linalg.norm(embeds, axis=1, keepdims=True)


def image_embeddings(vision_session, crops):
    batch = []
    for crop in crops:
        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        resized = cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_AREA)
        batch.append(((resized - MEAN) / STD).transpose(2, 0, 1))
    pixels = np.stack(batch).astype(np.float32)
    embeds = vision_session.run(None, {"pixel_values": pixels})[0]
    return embeds / np.linalg.norm(embeds, axis=1, keepdims=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", default="/workspace/wound/samples/licensed")
    ap.add_argument("--masks", default="/workspace/wound/samples/licensed/masks")
    ap.add_argument("--out", default="/tmp/clip_crops.json")
    ap.add_argument("--skin-boxes", type=int, default=5)
    args = ap.parse_args()

    vision, text = sessions()
    tokenizer = Tokenizer.from_file(f"{MODELS}/clip_tok.json")
    prompts = INJURY + NOT_INJURY
    tembeds = text_embeddings(text, tokenizer, prompts)
    logit_scale = 100.0

    rows = []
    for path in sorted(Path(args.samples).glob("*.jpg")):
        image = cv2.imread(str(path))
        h, w = image.shape[:2]
        mask_path = Path(args.masks) / path.name
        mask = None
        if mask_path.exists():
            raw = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
            if raw is not None:
                mask = cv2.resize(raw, (w, h), interpolation=cv2.INTER_NEAREST) > 127
        rng = np.random.default_rng(0)
        crops, labels = [], []
        if mask is not None and mask.any():
            ys, xs = np.nonzero(mask)
            x0, x1 = int(xs.min()), int(xs.max()) + 1
            y0, y1 = int(ys.min()), int(ys.max()) + 1
            pad = int(0.25 * max(x1 - x0, y1 - y0))
            bx0, by0 = max(0, x0 - pad), max(0, y0 - pad)
            bx1, by1 = min(w, x1 + pad), min(h, y1 + pad)
            bw, bh = bx1 - bx0, by1 - by0
            crops.append(image[by0:by1, bx0:bx1])
            labels.append("wound")
            taken = 0
            for _ in range(400):
                if taken >= args.skin_boxes:
                    break
                sx = int(rng.integers(0, max(1, w - bw)))
                sy = int(rng.integers(0, max(1, h - bh)))
                patch = mask[sy : sy + bh, sx : sx + bw]
                if patch.size and patch.mean() > 0.10:
                    continue
                crops.append(image[sy : sy + bh, sx : sx + bw])
                labels.append("skin")
                taken += 1
        else:
            # A healthy control: one centre crop and four random crops, all skin.
            side = int(0.4 * min(h, w))
            crops.append(image[(h - side) // 2 : (h + side) // 2, (w - side) // 2 : (w + side) // 2])
            labels.append("skin")
            for _ in range(4):
                sx = int(rng.integers(0, max(1, w - side)))
                sy = int(rng.integers(0, max(1, h - side)))
                crops.append(image[sy : sy + side, sx : sx + side])
                labels.append("skin")

        iembeds = image_embeddings(vision, crops)
        sims = logit_scale * iembeds @ tembeds.T
        probs = np.exp(sims - sims.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        wound_score = probs[:, : len(INJURY)].sum(axis=1)
        row = {
            "image": path.name,
            "labels": labels,
            "scores": [round(float(v), 4) for v in wound_score],
        }
        rows.append(row)
        wound = [s for s, l in zip(wound_score, labels) if l == "wound"]
        skin = [s for s, l in zip(wound_score, labels) if l == "skin"] or [float("nan")]
        print(
            f"{path.name:36s} wound={['%.3f' % v for v in wound]} "
            f"skin_max={max(skin):.3f} skin_mean={np.mean(skin):.3f}",
            flush=True,
        )

    Path(args.out).write_text(json.dumps(rows, indent=1))
    # AUC over all crops, wound vs skin.
    scored = [(s, 1) for r in rows for s, l in zip(r["scores"], r["labels"]) if l == "wound"]
    scored += [(s, 0) for r in rows for s, l in zip(r["scores"], r["labels"]) if l == "skin"]
    if scored:
        positives = [s for s, y in scored if y == 1]
        negatives = [s for s, y in scored if y == 0]
        wins = sum(1 for p in positives for n in negatives if p > n)
        ties = sum(1 for p in positives for n in negatives if p == n)
        auc = (wins + 0.5 * ties) / (len(positives) * len(negatives))
        print(f"\ncrops: {len(positives)} wound, {len(negatives)} skin; AUC={auc:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
