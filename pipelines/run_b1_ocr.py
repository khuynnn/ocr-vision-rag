import os
import sys
import json
import time
import yaml
import random
import argparse
import platform
import subprocess
import numpy as np
from datetime import datetime
from collections import defaultdict
from typing import List, Dict, Any

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.rendering.renderer import render_document_pages, resolve_pdf_path
from src.chunking.token_chunker import chunk_document_tokens
from src.storage.metadata_store import (
    compute_config_hash, file_sha256, save_ocr_tokens, load_ocr_tokens, save_chunks, load_chunks,
)
from src.retrieval.bm25_search import BM25Searcher
from src.evaluation.evaluator import gold_ranks, recall_mrr, compute_percentiles


def parse_args():
    p = argparse.ArgumentParser(description="Baseline B1: OCR-only")
    p.add_argument("--config", default="configs/b1_config.yaml")
    p.add_argument("--split", default="data/splits/dev_200.json")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--run_id", default=None)
    return p.parse_args()


def make_ocr_engine(cfg: Dict[str, Any]):
    """Returns (engine_name, engine_version, cache-key dict, fn(pages, doc_id) -> tokens).
    Engine libs are imported lazily: paddle and tesseract live in different conda envs."""
    ocr_cfg, dpi = cfg["ocr"], cfg["rendering"]["dpi"]
    if ocr_cfg["engine"] == "paddle":
        from src.ocr.paddle_runner import build_paddle_ocr, ocr_document_pages_paddle, get_paddle_version
        p = {**ocr_cfg["paddle"], "min_conf": ocr_cfg["min_conf"]}
        version = get_paddle_version()
        state = {}

        def run(pages, doc_id):
            if "ocr" not in state:  # load models only when a doc actually needs OCR
                state["ocr"] = build_paddle_ocr(p)
            return ocr_document_pages_paddle(pages, doc_id, state["ocr"])

        key = {"engine": "paddle", "version": version, "dpi": dpi, "reading_order": "xycut-v4",
               **{k: v for k, v in p.items() if k != "device"}}  # device doesn't change output
        return "paddle", version, key, run

    from src.ocr.tesseract_runner import ocr_document_pages_parallel, get_tesseract_version
    t = ocr_cfg["tesseract"]
    version = get_tesseract_version()

    def run(pages, doc_id):
        return ocr_document_pages_parallel(pages, doc_id, lang=t["lang"], psm=t["psm"],
                                           max_workers=t["max_workers"], min_conf=ocr_cfg["min_conf"])

    key = {"engine": "tesseract", "version": version, "lang": t["lang"], "psm": t["psm"],
           "min_conf": ocr_cfg["min_conf"], "dpi": dpi}
    return "tesseract", version, key, run


def write_run_meta(run_dir: str, cfg: Dict[str, Any], args, engine: str, engine_version: str) -> None:
    """Run-level metadata (require_b1 3.4): config hash, versions, hardware, seed, date."""
    def sh(cmd):
        try:
            return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=60).stdout.strip()
        except Exception:
            return ""
    with open(os.path.join(run_dir, "pip_freeze.txt"), "w") as f:
        f.write(sh(f"{sys.executable} -m pip freeze"))
    meta = {
        "date": datetime.now().isoformat(timespec="seconds"),
        "config_hash": compute_config_hash(cfg),
        "split": args.split,
        "seed": cfg["project"]["seed"],
        "git_commit": sh("git rev-parse --short HEAD") or None,
        "python": platform.python_version(),
        "ocr_engine": engine,
        "ocr_engine_version": engine_version,
        "cpu_count": os.cpu_count(),
        "ram_gb": round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9, 1),
        "gpu": sh("nvidia-smi --query-gpu=name --format=csv,noheader -i ${CUDA_VISIBLE_DEVICES:-0}") or None,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    }
    with open(os.path.join(run_dir, "run_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)


def main():
    args = parse_args()
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    seed = cfg["project"]["seed"]
    random.seed(seed)
    np.random.seed(seed)

    run_id = args.run_id or f"b1_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    run_dir = os.path.join(cfg["storage"]["runs_dir"], run_id)
    os.makedirs(run_dir, exist_ok=True)
    with open(os.path.join(run_dir, "config.yaml"), "w", encoding="utf-8") as f:
        yaml.dump(cfg, f, default_flow_style=False)

    engine, engine_version, ocr_key, run_ocr = make_ocr_engine(cfg)
    write_run_meta(run_dir, cfg, args, engine, engine_version)

    ocr_cfg, ch_cfg, ret_cfg = cfg["ocr"], cfg["chunking"], cfg["retrieval"]
    # Cache keys: everything that changes the OCR / chunk output (PDF hash is checked per document)
    ocr_hash = compute_config_hash(ocr_key)
    chunk_hash = compute_config_hash({
        "unit": ch_cfg["unit"], "chunk_size": ch_cfg["chunk_size"], "overlap": ch_cfg["overlap"],
        "cross_page": ch_cfg["cross_page"], "low_conf_threshold": ch_cfg["low_conf_threshold"],
        "ocr_hash": ocr_hash,
    })
    print(f"=== B1 run {run_id} | engine={engine} {engine_version} | ocr_hash={ocr_hash} chunk_hash={chunk_hash} ===")

    with open(args.split, "r", encoding="utf-8") as f:
        qas: List[Dict[str, Any]] = json.load(f)
    if args.limit:
        qas = qas[: args.limit]

    pred_path = os.path.join(run_dir, "predictions.jsonl")
    done = set()
    if os.path.exists(pred_path):
        with open(pred_path) as f:
            done = {json.loads(l)["question_id"] for l in f if l.strip()}
        print(f"Resuming: {len(done)} questions already done.")

    # ---------------- Stage 1: ingest (offline) ----------------
    unique_docs = sorted({q["doc_name"] for q in qas})
    doc_chunks: Dict[str, List[Dict[str, Any]]] = {}
    ingest_log: List[Dict[str, Any]] = []
    t0 = time.perf_counter()
    for idx, doc_id in enumerate(unique_docs, start=1):
        t_doc = time.perf_counter()
        pdf_path = resolve_pdf_path(doc_id)
        fhash = file_sha256(pdf_path)
        ocr_cached = True
        chunks = load_chunks(doc_id, cfg["storage"]["chunks_dir"], chunk_hash)
        if chunks is None:
            tokens = load_ocr_tokens(doc_id, cfg["storage"]["ocr_dir"], ocr_hash, file_hash=fhash, engine=engine)
            if tokens is None:
                ocr_cached = False
                pages = render_document_pages(pdf_path, doc_id, cfg["storage"]["pages_dir"], cfg["rendering"]["dpi"])
                tokens = run_ocr(pages, doc_id)
                save_ocr_tokens(tokens, doc_id, cfg["storage"]["ocr_dir"], ocr_hash, file_hash=fhash, engine=engine)
            chunks = chunk_document_tokens(
                tokens, doc_id, ch_cfg["chunk_size"], ch_cfg["overlap"], ch_cfg["cross_page"],
                ch_cfg["low_conf_threshold"],
            )
            save_chunks(chunks, doc_id, cfg["storage"]["chunks_dir"], chunk_hash)
        doc_chunks[doc_id] = chunks
        ingest_log.append({"doc_id": doc_id, "sec": round(time.perf_counter() - t_doc, 3),
                           "ocr_cached": ocr_cached, "n_chunks": len(chunks)})
        print(f"[{idx}/{len(unique_docs)}] {doc_id} | chunks={len(chunks)} | ocr_cached={ocr_cached}", flush=True)
    total_ingest = time.perf_counter() - t0
    with open(os.path.join(run_dir, "ingest_docs.jsonl"), "w") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in ingest_log)

    # ---------------- Stage 2: query (online) ----------------
    eval_k = sorted(ret_cfg["eval_k"])
    max_k = max(eval_k)
    thr = ret_cfg["evidence_match_threshold"]
    searchers = {d: BM25Searcher(doc_chunks[d]) for d in unique_docs}

    with open(pred_path, "a", encoding="utf-8") as pred_file:
        for qa in qas:
            if qa["qa_id"] in done:
                continue
            doc_id = qa["doc_name"]
            t_q = time.perf_counter()
            retrieved = searchers[doc_id].search(qa["question"], top_k=max_k)
            ret_sec = time.perf_counter() - t_q
            ranks = gold_ranks(retrieved, qa.get("evidence_context") or "", qa.get("evidence_page_no"), thr)

            rec = {
                "question_id": qa["qa_id"],
                "doc_id": doc_id,
                "domain": qa.get("domain"),
                "evidence_source": qa.get("evidence_source"),
                "question": qa["question"],
                "gold_answer": qa["answer"],
                "evidence_page_no": qa.get("evidence_page_no"),
                "n_chunks_in_doc": len(doc_chunks[doc_id]),
                "retrieved": [{"chunk_id": c["chunk_id"], "score": round(c["score"], 4), "pages": c["pages"]}
                              for c in retrieved],
                "gold_page_rank": ranks["page_rank"],
                "gold_evidence_rank": ranks["evidence_rank"],
                "latency": {"retrieval_sec": round(ret_sec, 5)},
            }
            pred_file.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # ---------------- Stage 3: aggregate ----------------
    with open(pred_path) as f:
        preds = [json.loads(l) for l in f if l.strip()]

    def block(rows):
        out = {"n": len(rows)}
        out["page"] = recall_mrr([r["gold_page_rank"] for r in rows], eval_k)
        out["evidence"] = recall_mrr([r["gold_evidence_rank"] for r in rows], eval_k)
        return out

    groups = defaultdict(list)
    for r in preds:
        groups[("evidence_source", r["evidence_source"])].append(r)
        groups[("domain", r["domain"])].append(r)
    metrics = {
        "run_id": run_id,
        "retrieval_scope": ret_cfg["scope"],
        "overall": block(preds),
        # questions whose document has <= k chunks: in-doc retrieval is trivially correct at k
        "trivial_docs_le_k": {k: sum(r["n_chunks_in_doc"] <= k for r in preds) for k in eval_k},
        "by_evidence_source": {g: block(v) for (t, g), v in sorted(groups.items()) if t == "evidence_source"},
        "by_domain": {g: block(v) for (t, g), v in sorted(groups.items()) if t == "domain"},
    }
    ocr_secs = [r["sec"] for r in ingest_log if not r["ocr_cached"]]
    timing = {
        "ingest_total_sec": round(total_ingest, 2),
        "ingest_docs_ocr_run": len(ocr_secs),
        "ingest_docs_from_cache": len(ingest_log) - len(ocr_secs),
        "ingest_ocr_sec_per_doc": compute_percentiles(ocr_secs),
        "ocr_engine": engine,
        "retrieval_latency": compute_percentiles([r["latency"]["retrieval_sec"] for r in preds]),
    }

    with open(os.path.join(run_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    with open(os.path.join(run_dir, "timing.json"), "w") as f:
        json.dump(timing, f, indent=2)

    o = metrics["overall"]
    print(f"\nn={o['n']} | page " + " ".join(f"R@{k}={o['page'][f'recall@{k}']:.3f}" for k in eval_k)
          + " | evidence " + " ".join(f"R@{k}={o['evidence'][f'recall@{k}']:.3f}" for k in eval_k))
    print(f"Saved to {run_dir}")


if __name__ == "__main__":
    main()
