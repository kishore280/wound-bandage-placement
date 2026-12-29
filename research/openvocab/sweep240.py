"""The 240-image sweep: 120 wound photos and 120 healthy feet, seed 0.

Reproduces `bandage licensed --sweep-folder ... --sweep-count 120 --sweep-seed 0`
and then runs the candidate rules on the same images, so the current detector and
each proposed rule are compared on identical files.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, "/workspace/wound/src")
sys.path.insert(0, "/workspace/exp")

from wound_bandage.config import DetectionConfig, GateConfig, OnnxConfig, Settings
from wound_bandage.detect_onnx import assert_plausible, wound_probability, _mask_from_probability
from wound_bandage.errors import ImplausibleMaskError
from wound_bandage.detect_color import _scan

IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def sample(folder: Path, count: int = 120, seed: int = 0) -> list[Path]:
    images = sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
    rng = np.random.default_rng(seed)
    take = min(count, len(images))
    chosen = [images[i] for i in rng.choice(len(images), size=take, replace=False)]
    return chosen


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--deposit", default="/tmp/deposit/inner")
    ap.add_argument("--out", required=True)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--stop", type=int, default=120)
    ap.add_argument("--clip", action="store_true")
    args = ap.parse_args()

    settings = Settings()
    detection = DetectionConfig()
    gates = GateConfig()
    onnx = OnnxConfig()
    clip = None
    if args.clip:
        from measure import Clip

        clip = Clip()

    rows = []
    for group, folder in (("wound", "wound_main"), ("healthy", "Nomal")):
        chosen = sample(Path(args.deposit) / folder)[args.start : args.stop]
        for path in chosen:
            image = cv2.imread(str(path))
            if image is None:
                continue
            probability = wound_probability(image, onnx)
            mask = _mask_from_probability(probability, onnx.threshold)
            try:
                assert_plausible(mask, gates)
                accepted, reason = True, ""
            except ImplausibleMaskError as error:
                accepted, reason = False, str(error)[:100]
            row = {
                "group": group,
                "image": path.name,
                "v6": accepted,
                "v6_reason": reason,
                "v6_peak": round(float(probability.max()), 4),
            }
            if clip is not None:
                scan = _scan(image, detection, gates)
                count, labels, stats, _ = cv2.connectedComponentsWithStats(
                    (scan.labels > 0).astype(np.uint8), connectivity=8
                )
                blobs = []
                for label in range(1, count):
                    area = float(stats[label, cv2.CC_STAT_AREA])
                    if area < 64:
                        continue
                    blob = labels == label
                    strength = float(scan.score[blob].mean())
                    blobs.append((area * strength, blob))
                blobs.sort(key=lambda item: -item[0])
                height, width = image.shape[:2]
                crops = []
                for _, blob in blobs[:5]:
                    ys, xs = np.nonzero(blob)
                    pad = int(0.25 * max(xs.max() - xs.min(), ys.max() - ys.min()) + 4)
                    x0, y0 = max(0, int(xs.min()) - pad), max(0, int(ys.min()) - pad)
                    x1, y1 = min(width, int(xs.max()) + pad), min(height, int(ys.max()) + pad)
                    crops.append(image[y0:y1, x0:x1])
                margins = clip.margin(crops)
                row["clip_best"] = round(max(margins), 3) if margins else None
                row["v6_peak_proposal"] = round(
                    float(max((probability[blob].max() for _, blob in blobs[:5]), default=0.0)), 4
                )
            rows.append(row)
            print(f"{group:8s} {path.name:24s} v6={row['v6']!s:5s} "
                  f"clip={row.get('clip_best')}", flush=True)
    Path(args.out).write_text(json.dumps(rows, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
