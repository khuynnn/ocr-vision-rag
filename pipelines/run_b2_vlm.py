"""Baseline B2: VLM-all (require_b2.md). Every page image of B1 -> VLM -> raw text per page.

  # start the server first: bash scripts/serve_vlm.sh
  .miniforge/envs/vlm/bin/python pipelines/run_b2_vlm.py --run_id b2_qwen7b_dev200
  .miniforge/envs/vlm/bin/python pipelines/run_b2_vlm.py --run_id b2_test --limit_docs 2 --max_pages 5

Resume = per-page cache (data/vlm_cache): re-running the same command only sends pages that are not cached yet
(and pages whose request failed). Output: data/vlm/{model}_{cfg_hash}/{doc_id}.parquet, one file per document,
written once all its pages are processed. Error / truncated / looping pages stay in the table with flags.
"""
import argparse
import json
import os
import platform
import random
import socket
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.storage.metadata_store import compute_config_hash, file_sha256
from src.vlm.cache import PageCache, cache_key, sha256_text
from src.vlm.client import VLMClient
from src.vlm.quality import quality_flags


def parse_args():
    p = argparse.ArgumentParser(description="Baseline B2: VLM-all")
    p.add_argument("--config", default="configs/b2_config.yaml")
    p.add_argument("--run_id", default=None)
    p.add_argument("--limit_docs", type=int, default=None, help="only the first N documents (sorted)")
    p.add_argument("--doc_filter", default=None, help="only documents whose doc_id contains this substring")
    p.add_argument("--max_pages", type=int, default=None, help="stop after N pages in total (testing)")
    p.add_argument("--concurrency", type=int, default=None, help="override run.concurrency (latency is only clean at 1)")
    return p.parse_args()


def sh(cmd: str) -> str:
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=60).stdout.strip()
    except Exception:
        return ""


def load_pages(cfg: Dict[str, Any]) -> Dict[str, List[int]]:
    """doc_id -> sorted page_idx list. Same docs as the split, same page set as the B1 page table."""
    inp = cfg["inputs"]
    docs = sorted({q["doc_name"] for q in json.load(open(inp["split"], encoding="utf-8"))})
    if inp["page_set"] == "b1_page_table":
        pm = pd.read_parquet(os.path.join(inp["b1_run_dir"], "page_metrics.parquet"), columns=["doc_id", "page_idx"])
        by_doc = pm.groupby("doc_id")["page_idx"].apply(lambda s: sorted(int(x) for x in s)).to_dict()
        return {d: by_doc[d] for d in docs if d in by_doc}
    out = {}
    for d in docs:
        folder = os.path.join(inp["pages_dir"], d.replace("/", "_"))
        if os.path.isdir(folder):
            out[d] = sorted(int(f[:-4]) for f in os.listdir(folder) if f.endswith(".png") and f[:-4].isdigit())
    return out


def write_run_meta(run_dir: str, cfg: Dict[str, Any], hashes: Dict[str, str], server: Dict[str, Any]) -> None:
    with open(os.path.join(run_dir, "pip_freeze.txt"), "w") as f:
        f.write(sh(f"{sys.executable} -m pip freeze"))
    meta = {
        "date": datetime.now().isoformat(timespec="seconds"),
        **hashes,
        "split": cfg["inputs"]["split"],
        "seed": cfg["project"]["seed"],
        "git_commit": sh("git rev-parse --short HEAD") or None,
        "python": platform.python_version(),
        "host": socket.gethostname(),
        "server": server,
        "gpus": sh("nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader") or None,
    }
    with open(os.path.join(run_dir, "run_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)


def pct(x, q):
    return round(float(np.percentile(x, q)), 3) if len(x) else None


def main():
    args = parse_args()
    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    random.seed(cfg["project"]["seed"])
    np.random.seed(cfg["project"]["seed"])
    vcfg, gen, img_params, qcfg, st = cfg["vlm"], cfg["gen_params"], cfg["image"], cfg["quality"], cfg["storage"]
    concurrency = args.concurrency or cfg["run"]["concurrency"]

    prompt = open(vcfg["prompt_file"], encoding="utf-8").read()
    prompt_hash = sha256_text(prompt)
    out_hash = compute_config_hash({"model": vcfg["model"], "prompt_hash": prompt_hash, "gen_params": gen, "image": img_params})
    out_dir = os.path.join(st["vlm_dir"], f"{vcfg['model'].split('/')[-1]}_{out_hash}")
    os.makedirs(out_dir, exist_ok=True)
    cache = PageCache(st["cache_dir"])

    run_id = args.run_id or f"b2_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    run_dir = os.path.join(st["runs_dir"], run_id)
    os.makedirs(run_dir, exist_ok=True)
    with open(os.path.join(run_dir, "config.yaml"), "w", encoding="utf-8") as f:
        yaml.dump(cfg, f, default_flow_style=False, sort_keys=False)

    client = VLMClient(vcfg["base_url"], vcfg["model"], prompt, gen, **vcfg["request"])
    server = client.server_info()
    if vcfg["model"] not in server.get("models", []):
        sys.exit(f"Server at {vcfg['base_url']} does not serve {vcfg['model']}: {server}. Start scripts/serve_vlm.sh first.")
    hashes = {"config_hash": compute_config_hash(cfg), "prompt_hash": prompt_hash, "out_hash": out_hash, "out_dir": out_dir}
    write_run_meta(run_dir, cfg, hashes, server)

    pages = load_pages(cfg)
    if args.doc_filter:
        pages = {d: v for d, v in pages.items() if args.doc_filter in d}
    if args.limit_docs:
        pages = dict(list(pages.items())[: args.limit_docs])
    n_total = sum(len(v) for v in pages.values())
    print(f"=== B2 run {run_id} | {vcfg['model']} | prompt {prompt_hash[:12]} | out {out_dir} | "
          f"{len(pages)} docs, {n_total} pages | concurrency={concurrency} ===", flush=True)

    gen_json, img_json = json.dumps(gen, sort_keys=True), json.dumps(img_params, sort_keys=True)
    warm = {"done": cfg["run"]["warmup_requests"] <= 0}
    warm_lock = threading.Lock()

    def process_page(doc_id: str, page: int) -> Dict[str, Any]:
        png = os.path.join(cfg["inputs"]["pages_dir"], doc_id.replace("/", "_"), f"{page}.png")
        base = {"doc_id": doc_id, "page_idx": page, "model": vcfg["model"], "prompt_hash": prompt_hash,
                "gen_params": gen_json, "image_params": img_json, "concurrency": concurrency}
        if not os.path.exists(png):
            resp = {"raw_text": None, "n_input_tokens": None, "n_output_tokens": None, "finish_reason": None,
                    "latency_sec": None, "status": "error", "error": f"missing image {png}", "n_attempts": 0}
            return {**base, **resp, "image_sha256": None, "cache_key": None, "from_cache": False,
                    **quality_flags(None, None, "error", qcfg)}
        img_sha = file_sha256(png)
        key = cache_key(vcfg["model"], prompt_hash, gen, img_params, img_sha)
        resp = cache.get(key)
        from_cache = resp is not None
        if not from_cache:
            with warm_lock:  # first real request warms up kernels / encoder; not counted
                if not warm["done"]:
                    for _ in range(cfg["run"]["warmup_requests"]):
                        client.transcribe(png)
                    warm["done"] = True
            resp = client.transcribe(png)
            resp["concurrency"] = concurrency  # latency is only "page alone" when this is 1
            if resp["status"] == "ok":
                cache.put(key, {**resp, "model": vcfg["model"], "prompt_hash": prompt_hash, "gen_params": gen,
                                "image_params": img_params, "image_sha256": img_sha,
                                "created_at": datetime.now().isoformat(timespec="seconds")})
        row = {**base, "concurrency": resp.get("concurrency", concurrency), "image_sha256": img_sha, "cache_key": key,
               "from_cache": from_cache, "raw_text": resp["raw_text"], "n_input_tokens": resp["n_input_tokens"],
               "n_output_tokens": resp["n_output_tokens"], "latency_sec": resp["latency_sec"],
               "finish_reason": resp["finish_reason"], "status": resp["status"], "error": resp.get("error"),
               "n_attempts": resp.get("n_attempts")}
        row.update(quality_flags(row["raw_text"], row["finish_reason"], row["status"], qcfg))
        return row

    log_f = open(os.path.join(run_dir, "vlm_pages.jsonl"), "a", encoding="utf-8")
    all_rows, docs_written, budget = [], 0, args.max_pages
    t_run = time.perf_counter()
    pool = ThreadPoolExecutor(max_workers=concurrency) if concurrency > 1 else None
    # Plan the (doc, todo) list first. With a pool, every page of every doc is submitted up front (FIFO), so workers
    # move straight on to the next doc instead of idling until the slowest page of the current doc is done
    # (15/12: per-doc pool.map left the server at 1 running request most of the time). Docs are still collected,
    # logged and written in order below.
    plan, b = [], budget
    for doc_id, plist in pages.items():
        todo = plist if b is None else plist[:max(b, 0)]
        if not todo:
            break
        plan.append((doc_id, plist, todo))
        if b is not None:
            b -= len(todo)
    futs = [[pool.submit(process_page, d, p) for p in todo] for d, _, todo in plan] if pool else None
    try:
        for i, (doc_id, plist, todo) in enumerate(plan, 1):
            t_doc = time.perf_counter()
            rows = [f.result() for f in futs[i - 1]] if pool else [process_page(doc_id, p) for p in todo]
            for r in rows:
                log_f.write(json.dumps({k: v for k, v in r.items() if k != "raw_text"}, ensure_ascii=False) + "\n")
            log_f.flush()
            all_rows += rows
            if budget is not None:
                budget -= len(todo)
            if len(todo) == len(plist):  # whole document processed -> write its parquet
                out = os.path.join(out_dir, doc_id.replace("/", "_") + ".parquet")
                pd.DataFrame(rows).to_parquet(out, index=False)
                json.dump({"doc_id": doc_id, "n_pages": len(rows), "n_errors": sum(r["is_error"] for r in rows),
                           "out_hash": out_hash, "prompt_hash": prompt_hash, "run_id": run_id,
                           "written_at": datetime.now().isoformat(timespec="seconds")},
                          open(out.replace(".parquet", ".meta.json"), "w"), indent=2)
                docs_written += 1
            new = [r for r in rows if not r["from_cache"] and r["status"] == "ok"]
            done_new = [r for r in all_rows if not r["from_cache"] and r["status"] == "ok"]
            left = n_total - len(all_rows)
            eta = left * np.mean([r["latency_sec"] for r in done_new]) / concurrency / 3600 if done_new else 0
            print(f"[{i}/{len(pages)}] {doc_id} | pages={len(todo)} new={len(new)} cached={sum(r['from_cache'] for r in rows)} "
                  f"err={sum(r['is_error'] for r in rows)} flagged={sum(r['is_flagged'] for r in rows)} | "
                  f"{time.perf_counter() - t_doc:.0f}s | left={left} eta~{eta:.1f}h", flush=True)
    finally:
        log_f.close()
        if pool:
            pool.shutdown(wait=False, cancel_futures=True)

    # ---------------- run summary ----------------
    df = pd.DataFrame(all_rows)
    ok = df[df.status == "ok"] if len(df) else df
    new = ok[~ok.from_cache] if len(ok) else ok
    clean = new[new.concurrency == 1] if len(new) else new  # latency measured with nothing else running
    summary = {
        "run_id": run_id, **hashes, "concurrency": concurrency, "wall_sec": round(time.perf_counter() - t_run, 1),
        "n_docs": len(pages), "n_docs_written": docs_written, "n_pages": len(df),
        "n_new_requests": int(len(new)), "n_from_cache": int(df.from_cache.sum()) if len(df) else 0,
        "flags": {k: int(df[k].sum()) for k in ("is_error", "is_empty", "is_truncated", "is_repetitive", "has_preamble",
                                                 "is_flagged")} if len(df) else {},
        "finish_reason": df.finish_reason.fillna("none").value_counts().to_dict() if len(df) else {},
        "tokens_per_page": {c: {"mean": round(float(ok[c].mean()), 1), "p50": pct(ok[c], 50), "p95": pct(ok[c], 95)}
                            for c in ("n_input_tokens", "n_output_tokens")} if len(ok) else {},
        "latency_sec_new_conc1": {"n": int(len(clean)), "mean": round(float(clean.latency_sec.mean()), 3) if len(clean) else None,
                                  "p50": pct(clean.latency_sec, 50), "p95": pct(clean.latency_sec, 95)},
    }
    json.dump(summary, open(os.path.join(run_dir, "vlm_run_summary.json"), "w"), indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
