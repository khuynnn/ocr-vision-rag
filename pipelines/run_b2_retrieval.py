"""B2-retrieval: does VLM text find the evidence better than OCR text? (extraction only, no answer generation)

The SAME chunker + in-doc BM25 + gold matching as B1 (pipelines/run_b1_ocr.py) is run on several page-text sources:
  ocr           PaddleOCR tokens (B1; must reproduce runs/b1_paddle_dev200_v2/metrics.json -> sanity check)
  vlm           B2 VLM text for every page (looping / truncated pages kept as-is)
  vlm_fallback  VLM, but OCR on pages flagged is_truncated / is_repetitive (cheap rule, no GT needed)
  oracle        per page the source with the lower CER vs GT (VLM only if gain_keep > delta) -> routing upper bound
  oracle_recall per page VLM only if its order-insensitive word recall vs GT beats OCR by > delta (content label)
Also: evidence_in_text on the gold evidence page only (is the evidence extracted at all, independent of BM25),
plus a format-robust variant (fuzzy, letters+digits only): GT evidence is LaTeX/markdown like VLM output, so the
word match can penalise OCR on formulas / tables ("MG=Sv-Swv" vs "M G = S_{v} - S_{wv}") -> sensitivity check.
Subsets: all / no_news / clean (no news, evidence page not gt_suspect).

  .miniforge/envs/paddle/bin/python pipelines/run_b2_retrieval.py
Writes runs/b2_retrieval_dev200_v2/{metrics.json, predictions.jsonl, evidence_page.parquet}.
"""
import argparse
import json
import os
import re
import sys
from collections import defaultdict

import pandas as pd
import yaml
from rapidfuzz import fuzz

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.chunking.token_chunker import chunk_document_tokens
from src.retrieval.bm25_search import BM25Searcher
from src.evaluation.evaluator import gold_ranks, recall_mrr, evidence_in_text

SOURCES = ["ocr", "vlm", "vlm_fallback", "oracle", "oracle_recall"]
FUZZY_THR = 85  # rapidfuzz partial_ratio (0-100) of the evidence inside the page, letters+digits only


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/b1_config.yaml")
    p.add_argument("--split", default="data/splits/dev_200.json")
    p.add_argument("--ocr_dir", default="data/ocr/paddle_e0f9025ea1")
    p.add_argument("--vlm_dir", default="data/vlm/Qwen2.5-VL-7B-Instruct_ff44cf483b")
    p.add_argument("--flags", default="runs/b2_dev200_v2/vlm_pages.jsonl")
    p.add_argument("--text_run", default="runs/b2_dev200_v2_text", help="page_metrics + error_analysis (oracle, gt_suspect)")
    p.add_argument("--oracle_delta", type=float, default=0.05)
    p.add_argument("--run_id", default="b2_retrieval_dev200_v2")
    return p.parse_args()


TABLE_RULE = re.compile(r"^\s*\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)*\|?\s*$")
FILLER = re.compile(r"^[\-_=|:.*#\\]+$")  # tokens that are only markup / fill-in blanks


def alnum(s: str) -> str:
    s = re.sub(r"\\[a-zA-Z]+", " ", s or "")  # drop LaTeX command names (\mathbf, \leftrightarrow ...)
    return re.sub(r"[^a-z0-9]", "", s.lower())


def evidence_fuzzy(evidence: str, text: str) -> bool:
    ev, tx = alnum(evidence), alnum(text)
    if not ev or not tx:
        return False
    return fuzz.partial_ratio(ev, tx, score_cutoff=FUZZY_THR) > 0


def vlm_words(raw: str):
    """VLM markdown -> plain words, kept as close to OCR words as possible (punctuation stays, like OCR tokens)."""
    out = []
    for line in (raw or "").splitlines():
        if TABLE_RULE.match(line):
            continue
        line = line.replace("|", " ").replace("**", " ").replace("\\_", "_")
        line = re.sub(r"^\s*#+\s+", "", line)
        out.extend(w for w in line.split() if not FILLER.match(w))
    return out


def to_tokens(page_words, doc_id):
    """{page_idx: [word, ...]} -> token dicts accepted by chunk_document_tokens (no bbox / conf for VLM)."""
    toks, idx = [], 0
    for page in sorted(page_words):
        pos = 0
        for w in page_words[page]:
            toks.append({"doc_id": doc_id, "page_idx": page, "token_idx": idx, "text": w, "conf": 1.0,
                         "char_start": pos, "char_end": pos + len(w)})
            pos += len(w) + 1
            idx += 1
    return toks


def main():
    a = parse_args()
    cfg = yaml.safe_load(open(a.config, encoding="utf-8"))
    ch, ret = cfg["chunking"], cfg["retrieval"]
    eval_k, thr = sorted(ret["eval_k"]), ret["evidence_match_threshold"]
    run_dir = os.path.join(cfg["storage"]["runs_dir"], a.run_id)
    os.makedirs(run_dir, exist_ok=True)

    qas = json.load(open(a.split, encoding="utf-8"))
    docs = sorted({q["doc_name"] for q in qas})

    flags = {}
    for l in open(a.flags):
        r = json.loads(l)
        flags[(r["doc_id"], r["page_idx"])] = bool(r.get("is_truncated")) or bool(r.get("is_repetitive"))
    pm = pd.read_parquet(os.path.join(a.text_run, "page_metrics.parquet"), columns=["doc_id", "page_idx", "gain_keep"])
    use_vlm_oracle = {(d, p): g > a.oracle_delta for d, p, g in zip(pm.doc_id, pm.page_idx, pm.gain_keep) if pd.notna(g)}
    ea = pd.read_parquet(os.path.join(a.text_run, "error_analysis.parquet"), columns=["doc_id", "page_idx", "gt_suspect"])
    gt_suspect = {(d, p) for d, p, s in zip(ea.doc_id, ea.page_idx, ea.gt_suspect) if s}
    ea2 = pd.read_parquet(os.path.join(a.text_run, "error_analysis.parquet"), columns=["doc_id", "page_idx", "r_ocr", "r_vlm"])
    use_vlm_recall = {(d, p): rv - ro > a.oracle_delta for d, p, ro, rv in zip(ea2.doc_id, ea2.page_idx, ea2.r_ocr, ea2.r_vlm)}

    # ---------- build per-source page words, chunks, searchers ----------
    page_words = {s: {} for s in SOURCES}  # source -> doc -> {page: words}
    searchers = {s: {} for s in SOURCES}
    n_chunks = {s: {} for s in SOURCES}
    route_stats = defaultdict(int)
    for doc in docs:
        key = doc.replace("/", "_") + ".parquet"
        tok = pd.read_parquet(os.path.join(a.ocr_dir, key))
        ocr = {int(p): list(g.sort_values("token_idx")["text"]) for p, g in tok.groupby("page_idx")} if not tok.empty else {}
        vf = os.path.join(a.vlm_dir, key)
        vlm = {}
        if os.path.exists(vf):
            d = pd.read_parquet(vf, columns=["page_idx", "raw_text", "status"])
            vlm = {int(p): vlm_words(t) for p, t, s in zip(d.page_idx, d.raw_text, d.status) if s == "ok"}
        pages = sorted(set(ocr) | set(vlm))
        fb, orc, orr = {}, {}, {}
        for p in pages:
            o2 = use_vlm_recall.get((doc, p), False)
            orr[p] = vlm.get(p, []) if o2 else ocr.get(p, [])
            route_stats["oracle_recall_vlm"] += o2
            loop = flags.get((doc, p), False)
            fb[p] = ocr.get(p, []) if loop else vlm.get(p, [])
            route_stats["fallback_to_ocr"] += loop
            o = use_vlm_oracle.get((doc, p), False)
            orc[p] = vlm.get(p, []) if o else ocr.get(p, [])
            route_stats["oracle_vlm"] += o
            route_stats["pages"] += 1
        for s, pw in (("ocr", ocr), ("vlm", vlm), ("vlm_fallback", fb), ("oracle", orc), ("oracle_recall", orr)):
            page_words[s][doc] = pw
            chunks = chunk_document_tokens(to_tokens(pw, doc), doc, ch["chunk_size"], ch["overlap"],
                                           ch["cross_page"], ch["low_conf_threshold"])
            searchers[s][doc] = BM25Searcher(chunks)
            n_chunks[s][doc] = len(chunks)

    # ---------- query ----------
    preds, ev_rows = [], []
    for qa in qas:
        doc, ev, ep = qa["doc_name"], qa.get("evidence_context") or "", qa.get("evidence_page_no")
        rec = {"question_id": qa["qa_id"], "doc_id": doc, "domain": qa.get("domain"),
               "evidence_source": qa.get("evidence_source"), "evidence_page_no": ep,
               "gt_suspect": (doc, ep) in gt_suspect}
        evr = {k: rec[k] for k in ("question_id", "doc_id", "domain", "evidence_source", "evidence_page_no", "gt_suspect")}
        for s in SOURCES:
            got = searchers[s][doc].search(qa["question"], top_k=max(eval_k))
            r = gold_ranks(got, ev, ep, thr)
            rec[s] = {"page_rank": r["page_rank"], "evidence_rank": r["evidence_rank"],
                      "top": [c["pages"][0] for c in got[:5]]}
            page_text = " ".join(page_words[s][doc].get(ep, []))
            evr[f"ev_in_page_{s}"] = evidence_in_text(ev, page_text, thr)
            evr[f"ev_fuzzy_{s}"] = evidence_fuzzy(ev, page_text)
        preds.append(rec)
        ev_rows.append(evr)

    with open(os.path.join(run_dir, "predictions.jsonl"), "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in preds)
    evdf = pd.DataFrame(ev_rows)
    evdf.to_parquet(os.path.join(run_dir, "evidence_page.parquet"), index=False)

    # ---------- aggregate ----------
    def block(rows):
        if not rows:
            return None
        out = {"n": len(rows)}
        for s in SOURCES:
            out[s] = {"page": recall_mrr([r[s]["page_rank"] for r in rows], eval_k),
                      "evidence": recall_mrr([r[s]["evidence_rank"] for r in rows], eval_k),
                      "evidence_in_gold_page": round(sum(e[f"ev_in_page_{s}"] for e in ev_by_id(rows)) / len(rows), 4),
                      "evidence_in_gold_page_fuzzy": round(sum(e[f"ev_fuzzy_{s}"] for e in ev_by_id(rows)) / len(rows), 4)}
        return out

    ev_index = {e["question_id"]: e for e in ev_rows}

    def ev_by_id(rows):
        return [ev_index[r["question_id"]] for r in rows]

    subsets = {"all": preds,
               "no_news": [r for r in preds if r["domain"] != "news"],
               "clean": [r for r in preds if r["domain"] != "news" and not r["gt_suspect"]]}
    groups = defaultdict(list)
    for r in preds:
        groups[("evidence_source", r["evidence_source"])].append(r)
        groups[("domain", r["domain"])].append(r)

    # questions where OCR and VLM disagree on finding the evidence (top-5)
    def hit(r, s, k=5):
        return r[s]["evidence_rank"] is not None and r[s]["evidence_rank"] <= k
    flips = {"vlm_only@5": [r["question_id"] for r in preds if hit(r, "vlm") and not hit(r, "ocr")],
             "ocr_only@5": [r["question_id"] for r in preds if hit(r, "ocr") and not hit(r, "vlm")]}

    metrics = {
        "run_id": a.run_id, "ocr_dir": a.ocr_dir, "vlm_dir": a.vlm_dir, "oracle_delta": a.oracle_delta,
        "route_stats": dict(route_stats),
        "n_chunks_total": {s: sum(v.values()) for s, v in n_chunks.items()},
        "subsets": {k: block(v) for k, v in subsets.items()},
        "by_evidence_source": {g: block(v) for (t, g), v in sorted(groups.items()) if t == "evidence_source"},
        "by_domain": {g: block(v) for (t, g), v in sorted(groups.items()) if t == "domain"},
        "flips": {k: {"n": len(v), "ids": v} for k, v in flips.items()},
    }
    json.dump(metrics, open(os.path.join(run_dir, "metrics.json"), "w"), indent=2)

    for name, b in metrics["subsets"].items():
        print(f"\n[{name}] n={b['n']}")
        for s in SOURCES:
            x = b[s]
            print(f"  {s:13s} page R@1/3/5={x['page']['recall@1']:.3f}/{x['page']['recall@3']:.3f}/{x['page']['recall@5']:.3f}"
                  f" | evid R@1/3/5={x['evidence']['recall@1']:.3f}/{x['evidence']['recall@3']:.3f}/{x['evidence']['recall@5']:.3f}"
                  f" | ev_in_gold_page={x['evidence_in_gold_page']:.3f} fuzzy={x['evidence_in_gold_page_fuzzy']:.3f}")
    print("\nroute:", dict(route_stats), "| flips:", {k: v["n"] for k, v in metrics["flips"].items()})
    print(f"Saved to {run_dir}")


if __name__ == "__main__":
    main()
