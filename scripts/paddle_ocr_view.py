"""Run PaddleOCR with the settings in configs/b1_config.yaml and save results for viewing.

Usage (paddle env):
    python scripts/paddle_ocr_view.py -i data/pages/paper_2305.02437v3/1.png
    python scripts/paddle_ocr_view.py -i data/pages/paper_2305.02437v3          # folder of images
    python scripts/paddle_ocr_view.py -i some.pdf

For each page writes to the output dir:
    <name>.png   word boxes (green = conf >= low_conf_threshold, red = below),
                 blue boxes = reading-order blocks, numbered in reading order
    <name>.txt   recognized text in reading order, one detected line per row
    <name>.json  lines (reading order) with block_id, line score and words (text, conf, bbox)
"""
import argparse
import json
import os
import sys

import cv2
import yaml
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.ocr.paddle_runner import build_paddle_ocr, ordered_lines

ap = argparse.ArgumentParser()
ap.add_argument("-i", "--input", required=True, help="image, folder of images, or PDF")
ap.add_argument("-o", "--out", default="runs/paddle_view")
ap.add_argument("--config", default="configs/b1_config.yaml")
args = ap.parse_args()

cfg = yaml.safe_load(open(args.config))
thr = cfg["chunking"]["low_conf_threshold"]
ocr = build_paddle_ocr({**cfg["ocr"]["paddle"], "min_conf": cfg["ocr"]["min_conf"]})
os.makedirs(args.out, exist_ok=True)

for res in ocr.predict(args.input):
    name = os.path.splitext(os.path.basename(res["input_path"] or "page"))[0]
    if res["page_index"] is not None:
        name += f"_p{res['page_index']}"

    img = Image.fromarray(cv2.cvtColor(res["doc_preprocessor_res"]["output_img"], cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(img)
    lines, n_low, blocks = [], 0, {}
    for line in ordered_lines(res):
        for w in line["words"]:
            low = w["conf"] < thr
            n_low += low
            draw.rectangle(w["bbox"], outline=(220, 30, 30) if low else (30, 160, 60), width=2)
        bb = blocks.setdefault(line["block_id"], list(line["bbox"]))
        bb[:] = [min(bb[0], line["bbox"][0]), min(bb[1], line["bbox"][1]),
                 max(bb[2], line["bbox"][2]), max(bb[3], line["bbox"][3])]
        lines.append({"block_id": line["block_id"], "text": line["text"], "line_score": round(line["score"], 4),
                      "words": [{**w, "conf": round(w["conf"], 4)} for w in line["words"]]})
    for bid, bb in blocks.items():
        draw.rectangle([bb[0] - 4, bb[1] - 4, bb[2] + 4, bb[3] + 4], outline=(40, 90, 230), width=3)
        draw.text((bb[0] - 4, bb[1] - 16), str(bid), fill=(40, 90, 230))

    base = os.path.join(args.out, name)
    img.save(base + ".png")
    with open(base + ".txt", "w", encoding="utf-8") as f:
        f.write("\n".join(l["text"] for l in lines))
    with open(base + ".json", "w", encoding="utf-8") as f:
        json.dump(lines, f, ensure_ascii=False, indent=1)
    n_words = sum(len(l["words"]) for l in lines)
    print(f"{base}.png | {len(lines)} lines, {len(blocks)} blocks, {n_words} words, {n_low} with conf < {thr}")
