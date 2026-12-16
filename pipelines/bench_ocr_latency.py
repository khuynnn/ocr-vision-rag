"""B1 (require_b2 §3, cost/page): PaddleOCR latency PER PAGE, measured like the VLM pilot.

Same page images as B1/B2 (data/pages/{doc}/{page}.png), same OCR config as B1 (configs/b1_config.yaml),
one page at a time, model load and warm-up excluded. Time = ocr.predict(page) + reading order (XY-cut),
i.e. everything needed to get the page text. Pages are a stratified sample over domains (or --all).

  .miniforge/envs/paddle/bin/python pipelines/bench_ocr_latency.py                 # 120 pages
  .miniforge/envs/paddle/bin/python pipelines/bench_ocr_latency.py --all           # 813 pages

Writes runs/{run_id}/latency_pages.csv and latency_summary.json.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.ocr.paddle_runner import build_paddle_ocr, get_paddle_version, ordered_lines  # noqa: E402


def pct(x, q):
    return round(float(np.percentile(x, q)), 3)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/b1_config.yaml")
    p.add_argument("--pages_from", default="runs/b2_dev200_v2_text/page_metrics.parquet", help="page table (doc_id, page_idx, domain)")
    p.add_argument("--n", type=int, default=120, help="sample size (stratified by domain)")
    p.add_argument("--all", action="store_true")
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--run_id", default="b1_ocr_latency")
    p.add_argument("--vlm_summary", default="runs/b2_dev200_v2_pilot/vlm_run_summary.json")
    args = p.parse_args()

    cfg = yaml.safe_load(open(args.config))
    ocr_cfg = {**cfg["ocr"]["paddle"], "min_conf": cfg["ocr"]["min_conf"]}  # same as run_b1_ocr.py
    pages_dir = cfg["storage"]["pages_dir"]
    pm = pd.read_parquet(args.pages_from, columns=["doc_id", "page_idx", "domain"])
    if not args.all and args.n < len(pm):
        # proportional per domain, at least 3 pages per domain
        share = pm.domain.value_counts(normalize=True)
        parts = [g.sample(min(len(g), max(3, round(share[d] * args.n))), random_state=42) for d, g in pm.groupby("domain")]
        pm = pd.concat(parts)
    pm = pm.sort_values(["doc_id", "page_idx"]).reset_index(drop=True)
    pm["image_path"] = [os.path.join(pages_dir, d.replace("/", "_"), f"{int(i)}.png") for d, i in zip(pm.doc_id, pm.page_idx)]
    pm = pm[pm.image_path.map(os.path.exists)].reset_index(drop=True)
    print(f"pages={len(pm)} | device={ocr_cfg.get('device')} | {get_paddle_version()}", flush=True)

    t0 = time.perf_counter()
    ocr = build_paddle_ocr(ocr_cfg)
    load_sec = time.perf_counter() - t0
    for path in pm.image_path[: args.warmup]:  # kernels / memory pools: not counted
        ordered_lines(ocr.predict([path])[0])
    print(f"model load {load_sec:.1f}s, warm-up {args.warmup} pages done", flush=True)

    rows = []
    for i, r in pm.iterrows():
        t = time.perf_counter()
        res = ocr.predict([r.image_path])[0]
        lines = ordered_lines(res)
        sec = time.perf_counter() - t
        rows.append({"doc_id": r.doc_id, "page_idx": int(r.page_idx), "domain": r.domain, "latency_sec": round(sec, 4),
                     "n_lines": len(lines), "n_chars": sum(len(l["text"]) for l in lines)})
        if (i + 1) % 20 == 0 or i + 1 == len(pm):
            print(f"[{i + 1}/{len(pm)}] mean so far {np.mean([x['latency_sec'] for x in rows]):.3f}s/page", flush=True)

    df = pd.DataFrame(rows)
    run_dir = os.path.join("runs", args.run_id)
    os.makedirs(run_dir, exist_ok=True)
    df.to_csv(os.path.join(run_dir, "latency_pages.csv"), index=False)
    lat = df.latency_sec
    summary = {
        "run_id": args.run_id, "engine": get_paddle_version(), "device": ocr_cfg.get("device"),
        "n_pages": len(df), "sampling": "all" if args.all else f"stratified by domain, n={args.n}, seed 42",
        "model_load_sec": round(load_sec, 1), "warmup_pages": args.warmup,
        "latency_sec_per_page": {"mean": round(float(lat.mean()), 3), "p50": pct(lat, 50), "p90": pct(lat, 90), "p95": pct(lat, 95),
                                 "max": round(float(lat.max()), 3)},
        "by_domain_mean": df.groupby("domain").latency_sec.mean().round(3).to_dict(),
    }
    if os.path.exists(args.vlm_summary):
        v = json.load(open(args.vlm_summary)).get("latency_sec_new_conc1", {})
        if v.get("mean"):
            summary["vlm_conc1_latency_sec_per_page"] = v
            summary["vlm_over_ocr_ratio_mean"] = round(v["mean"] / float(lat.mean()), 1)
            summary["vlm_over_ocr_ratio_p50"] = round(v["p50"] / pct(lat, 50), 1)
    json.dump(summary, open(os.path.join(run_dir, "latency_summary.json"), "w"), indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
