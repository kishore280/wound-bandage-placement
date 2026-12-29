"""Proposals + two verifiers: colour blobs, the V6 wound model, and CLIP.

For every photograph this writes one record with, for each candidate region:

* the colour detector's blob (box, area, mean redness/darkness score),
* the peak probability the V6 segmentation model gives that blob,
* the CLIP injury margin on that blob's crop,

plus the V6 model's own accepted mask and its Dice against a ground-truth mask
when one exists. The point is to see whether a cheap verifier can turn a
high-recall, low-precision proposal generator (the colour detector) into a
detector that keeps the V6 model's specificity on clean skin.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

import sys

sys.path.insert(0, "/workspace/wound/src")

from wound_bandage.config import DetectionConfig, GateConfig, OnnxConfig, Settings
from wound_bandage.detect_color import _scan
from wound_bandage.detect_onnx import assert_plausible, wound_probability, _mask_from_probability
from wound_bandage.errors import ImplausibleMaskError
from wound_bandage.metrics import dice

MODELS = "/workspace/models"
MEAN = np.array([0.48145466, 0.4578275, 0.40821073], np.float32)
STD = np.array([0.26862954, 0.26130258, 0.27577711], np.float32)
IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

INJURY = [
    "a photo of a wound",
    "a photo of a cut",
    "a photo of an abrasion",
    "a photo of a scrape",
    "a photo of blood",
    "a photo of a burn",
    "a photo of a skin injury",
    "a photo of a laceration",
]
NOT_INJURY = [
    "a photo of intact skin",
    "a photo of a clean arm",
    "a photo of a hand",
    "a photo of a band-aid",
    "a photo of a plaster on skin",
    "a photo of a bandage",
    "a photo of a healed scar",
    "a photo of a mole",
    "a photo of a wrinkle",
    "a photo of a shadow on skin",
    "a photo of a fingernail",
    "a photo of clothing",
]


class Clip:
    def __init__(self) -> None:
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        options.log_severity_level = 3
        self.vision = ort.InferenceSession(
            f"{MODELS}/clip_vision.onnx", sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        text = ort.InferenceSession(
            f"{MODELS}/clip_text.onnx", sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        tokenizer = Tokenizer.from_file(f"{MODELS}/clip_tok.json")
        prompts = INJURY + NOT_INJURY
        encodings = [tokenizer.encode(p) for p in prompts]
        length = max(len(e.ids) for e in encodings)
        ids = np.zeros((len(prompts), length), np.int64)
        for row, encoding in enumerate(encodings):
            ids[row, : len(encoding.ids)] = encoding.ids
        embeds = text.run(None, {"input_ids": ids})[0]
        self.text = embeds / np.linalg.norm(embeds, axis=1, keepdims=True)

    def margin(self, crops):
        if not crops:
            return []
        batch = []
        for crop in crops:
            if crop.size == 0 or min(crop.shape[:2]) < 8:
                crop = np.zeros((32, 32, 3), np.uint8)
            rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            resized = cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_AREA)
            batch.append(((resized - MEAN) / STD).transpose(2, 0, 1))
        embeds = self.vision.run(None, {"pixel_values": np.stack(batch).astype(np.float32)})[0]
        embeds = embeds / np.linalg.norm(embeds, axis=1, keepdims=True)
        sims = 100.0 * embeds @ self.text.T
        injury = sims[:, : len(INJURY)].max(axis=1)
        other = sims[:, len(INJURY) :].max(axis=1)
        return (injury - other).tolist()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", required=True)
    ap.add_argument("--masks", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--long-side", type=int, default=1000)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--top", type=int, default=5)
    args = ap.parse_args()

    settings = Settings()
    detection = DetectionConfig()
    gates = GateConfig()
    onnx = OnnxConfig()
    clip = Clip()

    files = sorted(p for p in Path(args.folder).iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
    if args.limit:
        files = files[: args.limit]
    rows = []
    for path in files:
        image = cv2.imread(str(path))
        h, w = image.shape[:2]
        scale = args.long_side / max(h, w)
        if scale < 1:
            image = cv2.resize(image, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
        height, width = image.shape[:2]
        total = float(height * width)

        probability = wound_probability(image, onnx)
        v6_mask = _mask_from_probability(probability, onnx.threshold)
        try:
            assert_plausible(v6_mask, gates)
            v6_ok = True
            v6_reason = ""
        except ImplausibleMaskError as error:
            v6_ok = False
            v6_reason = str(error)[:120]

        scan = _scan(image, detection, gates)
        proposals = []
        count, labels, stats, _ = cv2.connectedComponentsWithStats(
            (scan.labels > 0).astype(np.uint8), connectivity=8
        )
        blobs = []
        for label in range(1, count):
            area = float(stats[label, cv2.CC_STAT_AREA])
            if area < 64:
                continue
            mask = labels == label
            strength = float(scan.score[mask].mean())
            blobs.append((area * strength, label, area, mask))
        blobs.sort(key=lambda item: -item[0])
        crops = []
        for _, label, area, mask in blobs[: args.top]:
            ys, xs = np.nonzero(mask)
            pad = int(0.25 * max(xs.max() - xs.min(), ys.max() - ys.min()) + 4)
            x0, y0 = max(0, int(xs.min()) - pad), max(0, int(ys.min()) - pad)
            x1, y1 = min(width, int(xs.max()) + pad), min(height, int(ys.max()) + pad)
            crops.append(image[y0:y1, x0:x1])
            proposals.append(
                {
                    "box": [x0, y0, x1, y1],
                    "area_px": int(area),
                    "area_fraction": round(area / total, 5),
                    "colour_strength": round(float(scan.score[mask].mean()), 2),
                    "v6_peak": round(float(probability[mask].max()), 4),
                    "v6_mean": round(float(probability[mask].mean()), 4),
                }
            )
        margins = clip.margin(crops)
        for proposal, margin in zip(proposals, margins):
            proposal["clip_margin"] = round(float(margin), 3)

        row = {
            "image": path.name,
            "shape": [height, width],
            "v6_ok": v6_ok,
            "v6_reason": v6_reason,
            "v6_area_fraction": round(float((v6_mask > 0).mean()), 5),
            "proposals": proposals,
        }
        if args.masks:
            mask_path = Path(args.masks) / path.name
            if mask_path.exists():
                raw = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
                if raw is not None:
                    gt = cv2.resize(raw, (width, height), interpolation=cv2.INTER_NEAREST) > 127
                    row["gt_dice_v6"] = round(float(dice(v6_mask > 0, gt)), 3)
                    row["gt_area_fraction"] = round(float(gt.mean()), 5)
        rows.append(row)
        best = max(proposals, key=lambda p: p.get("clip_margin", -9), default=None)
        print(
            f"{path.name:34s} v6={'Y' if v6_ok else 'n'} "
            f"proposals={len(proposals)} "
            f"bestclip={best['clip_margin'] if best else float('nan')} "
            f"v6peak={max([p['v6_peak'] for p in proposals], default=0):.3f}",
            flush=True,
        )
    Path(args.out).write_text(json.dumps(rows, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
