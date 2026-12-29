"""Coarse-to-fine CLIP window search: an open-vocabulary wound detector on CPU.

No detector weights trained on wounds are involved. The image is scanned by a
pyramid of windows; each window is scored by CLIP against a fixed prompt set, and
the best-scoring window is refined twice around itself. That is the classic
"sliding window + text-image similarity" detector, which is what the open-vocab
detector route collapses to on a machine that cannot hold GroundingDINO.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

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

    def score(self, crops: list[np.ndarray]) -> np.ndarray:
        batch = []
        for crop in crops:
            rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            resized = cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_AREA)
            batch.append(((resized - MEAN) / STD).transpose(2, 0, 1))
        embeds = self.vision.run(None, {"pixel_values": np.stack(batch).astype(np.float32)})[0]
        embeds = embeds / np.linalg.norm(embeds, axis=1, keepdims=True)
        sims = 100.0 * embeds @ self.text.T
        injury = sims[:, : len(INJURY)].max(axis=1)
        other = sims[:, len(INJURY) :].max(axis=1)
        return injury - other


def windows(box, fraction: float, stride_fraction: float):
    x0, y0, x1, y1 = box
    width, height = x1 - x0, y1 - y0
    size = int(fraction * min(width, height))
    if size < 48:
        return []
    step = max(16, int(stride_fraction * size))
    out = []
    y = y0
    while y + size <= y1:
        x = x0
        while x + size <= x1:
            out.append((x, y, x + size, y + size))
            x += step
        y += step
    return out


def search(clip: Clip, image: np.ndarray, levels: int = 3, keep: int = 2):
    """Coarse-to-fine: a window grid over the frame, then refine around the best.

    Returns the best window and its score across every level, so a wound that is
    only found at the finest level is not thrown away for being small.
    """
    height, width = image.shape[:2]
    current = windows((0, 0, width, height), 0.55, 0.25)
    scored: list[tuple[tuple[int, int, int, int], float]] = []
    for _ in range(levels):
        if not current:
            break
        crops = [image[y0:y1, x0:x1] for (x0, y0, x1, y1) in current]
        scores = clip.score(crops)
        scored.extend((current[i], float(scores[i])) for i in range(len(current)))
        order = np.argsort(-scores)[:keep]
        current = []
        for index in order:
            current.extend(windows(scored[-len(scores) + index][0], 0.5, 0.5))
    if not scored:
        return None, 0.0
    best = max(scored, key=lambda pair: pair[1])
    return best[0], best[1]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", required=True)
    ap.add_argument("--out", default="")
    ap.add_argument("--long-side", type=int, default=1000)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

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
        started = time.time()
        box, score = search(clip, image)
        rows.append({"image": path.name, "score": round(score, 4), "box": box})
        print(f"{path.name:34s} {time.time() - started:4.1f}s score={score:.3f} box={box}", flush=True)
    if args.out:
        Path(args.out).write_text(json.dumps(rows, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
