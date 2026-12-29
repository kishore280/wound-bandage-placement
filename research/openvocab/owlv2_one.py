"""One image, one process: OWLv2 zero-shot scores (keeps peak memory to a single run)."""
from __future__ import annotations

import argparse
import json
import sys
import time

import cv2
import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

MODELS = "/workspace/models"
MEAN = np.array([0.48145466, 0.4578275, 0.40821073], np.float32)
STD = np.array([0.26862954, 0.26130258, 0.27577711], np.float32)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--model", default="owlv2_q.onnx")
    ap.add_argument("--tokenizer", default="owlv2_tok.json")
    ap.add_argument("--size", type=int, default=960)
    ap.add_argument("--long-side", type=int, default=1000)
    ap.add_argument(
        "--queries",
        default="a photo of a wound|a photo of a cut|a photo of a scrape|"
        "a photo of an abrasion|a photo of blood|a photo of a bandage",
    )
    ap.add_argument("--topk", type=int, default=5)
    args = ap.parse_args()
    queries = args.queries.split("|")

    image = cv2.imread(args.image)
    h, w = image.shape[:2]
    scale = args.long_side / max(h, w)
    if scale < 1:
        image = cv2.resize(image, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    h, w = image.shape[:2]

    tokenizer = Tokenizer.from_file(f"{MODELS}/{args.tokenizer}")
    encodings = [tokenizer.encode(q) for q in queries]
    length = max(len(e.ids) for e in encodings)
    ids = np.zeros((len(queries), length), np.int64)
    mask = np.zeros((len(queries), length), np.int64)
    for row, encoding in enumerate(encodings):
        ids[row, : len(encoding.ids)] = encoding.ids
        mask[row, : len(encoding.ids)] = 1

    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    resized = cv2.resize(rgb, (args.size, args.size), interpolation=cv2.INTER_AREA)
    pixel_values = ((resized - MEAN) / STD).transpose(2, 0, 1)[None].astype(np.float32)

    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.log_severity_level = 3
    started = time.time()
    sess = ort.InferenceSession(
        f"{MODELS}/{args.model}", sess_options=options, providers=["CPUExecutionProvider"]
    )
    logits, boxes, _, _ = sess.run(
        None,
        {"input_ids": ids, "attention_mask": mask, "pixel_values": pixel_values},
    )
    elapsed = time.time() - started
    scores = 1.0 / (1.0 + np.exp(-logits[0]))  # [patches, queries]
    best = scores.max(axis=1)
    order = np.argsort(-best)[: args.topk]
    grid = int(round(np.sqrt(scores.shape[0])))
    top = []
    for index in order:
        cx, cy, bw, bh = boxes[0, index]
        top.append(
            {
                "score": round(float(best[index]), 4),
                "query": queries[int(np.argmax(scores[index]))],
                "patch": [int(index // grid), int(index % grid)],
                "box": [
                    round(float((cx - bw / 2) * w), 1),
                    round(float((cy - bh / 2) * h), 1),
                    round(float((cx + bw / 2) * w), 1),
                    round(float((cy + bh / 2) * h), 1),
                ],
            }
        )
    print(
        json.dumps(
            {
                "image": args.image.split("/")[-1],
                "seconds": round(elapsed, 1),
                "per_query_max": [round(float(v), 4) for v in scores.max(axis=0)],
                "queries": queries,
                "top": top,
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
