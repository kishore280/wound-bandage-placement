"""Detection-only evaluation harness for the wound pipeline.

Runs the configured detector over a folder of photos and writes one JSON row per
photo: whether the mask passed the pipeline's assertions, the mask area, the peak
probability, and (optionally) whether a placement was produced and its numbers.

Usage:
    python eval.py --detector onnx --folder samples/web --out /tmp/web_onnx.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, "/workspace/wound/src")

from wound_bandage.config import Settings
from wound_bandage.imageio import downscale, load_image
from wound_bandage.pipeline import run_placement

IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def mask_from_prob(prob: np.ndarray, threshold: float) -> np.ndarray:
    from wound_bandage.mask import fill_holes, largest_component

    return fill_holes(largest_component((prob >= threshold).astype(np.uint8)))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--detector", default="onnx")
    ap.add_argument("--folder", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--long-side", type=int, default=1400)
    ap.add_argument("--place", action="store_true", help="also run the placement")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    settings = Settings()
    settings = Settings(detection=settings.detection.__class__(mode=args.detector))
    folder = Path(args.folder)
    files = sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
    if args.limit:
        files = files[: args.limit]

    rows = []
    for path in files:
        image = downscale(load_image(path), args.long_side)
        row = {"name": path.name, "shape": list(image.shape[:2])}
        try:
            if args.place:
                result = run_placement(image, settings)
                row["detected"] = True
                row["placed"] = True
                row["wound_px"] = int((result.wound_mask > 0).sum())
                row["area_fraction"] = row["wound_px"] / float(
                    image.shape[0] * image.shape[1]
                )
                row["detector"] = result.detector
            else:
                from wound_bandage.detect import diagnose

                diagnosis = diagnose(image, settings)
                row["detected"] = bool(diagnosis.accepted)
                row["gate"] = diagnosis.failure
                row["message"] = diagnosis.message[:160]
                if diagnosis.candidate_mask is not None:
                    row["wound_px"] = int((diagnosis.candidate_mask > 0).sum())
                    row["area_fraction"] = row["wound_px"] / float(
                        image.shape[0] * image.shape[1]
                    )
        except Exception as error:  # noqa: BLE001 - the harness records every failure
            row["detected"] = False
            row["placed"] = False
            row["error"] = f"{type(error).__name__}: {error}"[:200]
        rows.append(row)
        print(f"{row['name']:36s} detected={row['detected']!s:5s} "
              f"{row.get('gate', '')[:40]} {row.get('error', '')[:60]}", flush=True)
    Path(args.out).write_text(json.dumps(rows, indent=1))
    fired = sum(1 for r in rows if r["detected"])
    print(f"\n{fired}/{len(rows)} fired -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
