"""B1 text evaluation (require_b1 2.6-2.8, 3.2): page-level CER/WER/NED of OCR vs GT, VLM vs GT, OCR vs VLM.

Reads the OCR cache (no OCR is run), GT and the precomputed Qwen2.5-VL output of OHR-Bench.
Writes runs/{run_id}/page_metrics.parquet, text_metrics.json, conf_thresholds.csv, page_texts.jsonl.

  python pipelines/eval_b1_text.py --run_id b1_paddle_dev200
  python pipelines/eval_b1_text.py --run_id b1_tess_dev200 --ocr_dir data/ocr/tesseract_8e28f718ae
"""
import argparse
import glob
import json
import os
import sys
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.evaluation.text_metrics import VARIANTS, normalize, page_tags, text_scores
from src.storage.metadata_store import compute_config_hash

PAIRS = {"ocr_gt": ("gt", "ocr"), "vlm_gt": ("gt", "vlm"), "ocr_vlm": ("vlm", "ocr")}  # name: (ref, hyp)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/b1_config.yaml")
    p.add_argument("--split", default="data/splits/dev_200.json")
    p.add_argument("--run_id", required=True)
    p.add_argument("--ocr_dir", default=None, help="OCR cache folder; default = the one of the current config")
    p.add_argument("--vlm_dir", default=None,
                   help="B2 output folder (data/vlm/{model}_{hash}, one parquet per doc). "
                        "Default: the precomputed OHR-Bench Qwen2.5-VL json (data/ohrbench/Qwen2.5-VL)")
    return p.parse_args()


def ocr_cache_dir(cfg):
    from pipelines.run_b1_ocr import make_ocr_engine  # imports the engine lib (paddle env for paddle)
    engine, _, key, _ = make_ocr_engine(cfg)
    return os.path.join(cfg["storage"]["ocr_dir"], f"{engine}_{compute_config_hash(key)}")


def load_ref_pages(root, doc_id):
    """OHR-Bench json -> {page_idx: raw text}. Domain folders differ from split domains, so glob."""
    name = doc_id.split("/", 1)[1]
    hits = glob.glob(f"data/ohrbench/{root}/*/{glob.escape(name)}.json")
    if not hits:
        return None
    pages = defaultdict(list)
    for e in json.load(open(hits[0], encoding="utf-8")):
        pages[int(e["page_idx"])].append(e.get("text") or "")
    return {k: "\n".join(v) for k, v in pages.items()}


def load_b2_pages(vlm_dir, doc_id):
    """B2 parquet -> {page_idx: raw_text}. Only status=ok pages; flagged pages (truncated / looping) are kept,
    as in require_b2 (they are part of what the VLM really produces)."""
    f = os.path.join(vlm_dir, doc_id.replace("/", "_") + ".parquet")
    if not os.path.exists(f):
        return None
    d = pd.read_parquet(f, columns=["page_idx", "raw_text", "status"])
    d = d[d.status == "ok"]
    return {int(p): t or "" for p, t in zip(d.page_idx, d.raw_text)}


def agg(df, col, ref_len_col):
    v = df[[col, ref_len_col]].dropna()
    if v.empty:
        return None
    x = v[col].clip(upper=1.0)  # per-page mean / percentiles: clipped at 1 (insertions can explode CER)
    return {"n": len(v), "mean": round(x.mean(), 4), "p50": round(x.median(), 4), "p90": round(x.quantile(0.9), 4),
            "micro": round((v[col] * v[ref_len_col]).sum() / v[ref_len_col].sum(), 4)}  # total edits / total ref


def conf_threshold_table(words, thresholds):
    """words: list of (conf, is_wrong). For each threshold: share flagged, precision/recall of 'flag = wrong'."""
    conf = np.array([w[0] for w in words])
    wrong = np.array([w[1] for w in words])
    rows = []
    for t in thresholds:
        flag = conf < t
        tp = (flag & wrong).sum()
        prec = tp / flag.sum() if flag.sum() else 0.0
        rec = tp / wrong.sum() if wrong.sum() else 0.0
        rows.append({"threshold": t, "flagged_share": round(flag.mean(), 4), "precision": round(prec, 4),
                     "recall": round(rec, 4), "f1": round(2 * prec * rec / (prec + rec), 4) if tp else 0.0})
    return pd.DataFrame(rows), round(wrong.mean(), 4)


def main():
    args = parse_args()
    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    ev = cfg["evaluation"]
    low_thr = cfg["chunking"]["low_conf_threshold"]
    ocr_dir = args.ocr_dir or ocr_cache_dir(cfg)
    run_dir = os.path.join(cfg["storage"]["runs_dir"], args.run_id)
    os.makedirs(run_dir, exist_ok=True)
    print(f"OCR cache: {ocr_dir}", flush=True)

    docs = sorted({(q["doc_name"], q["domain"]) for q in json.load(open(args.split, encoding="utf-8"))})
    rows, words, missing = [], [], defaultdict(list)
    texts_f = open(os.path.join(run_dir, "page_texts.jsonl"), "w", encoding="utf-8")
    for i, (doc_id, domain) in enumerate(docs, 1):
        gt = load_ref_pages("gt", doc_id)
        if not gt:
            missing["no_gt_file"].append(doc_id)
            continue
        vlm = (load_b2_pages(args.vlm_dir, doc_id) if args.vlm_dir else load_ref_pages("Qwen2.5-VL", doc_id)) or {}
        f = os.path.join(ocr_dir, doc_id.replace("/", "_") + ".parquet")
        if not os.path.exists(f):
            missing["no_ocr_file"].append(doc_id)
            continue
        tok = pd.read_parquet(f)
        tok_by_page = {p: g.sort_values("token_idx") for p, g in tok.groupby("page_idx")} if not tok.empty else {}

        for page, gt_raw in sorted(gt.items()):
            if not normalize(gt_raw):
                continue  # empty GT page (e.g. blank / figure only)
            t = tok_by_page.get(page)
            conf = t["conf"].to_numpy() if t is not None else np.array([])
            raw = {"gt": gt_raw, "vlm": vlm.get(page, ""), "ocr": " ".join(t["text"]) if t is not None else ""}
            row = {"doc_id": doc_id, "page_idx": page, "domain": domain, **page_tags(gt_raw),
                   "has_vlm": bool(normalize(raw["vlm"])), "has_ocr": t is not None,
                   "n_words_ocr": len(conf),
                   "conf_mean": float(conf.mean()) if len(conf) else None,
                   "conf_p10": float(np.percentile(conf, 10)) if len(conf) else None,
                   "low_conf_ratio": float((conf < low_thr).mean()) if len(conf) else None}
            norm = {}
            for v in VARIANTS:
                norm[v] = {s: normalize(x, v) for s, x in raw.items()}
                row[f"len_gt_{v}"] = len(norm[v]["gt"]) or None
                row[f"len_vlm_{v}"] = len(norm[v]["vlm"]) or None
                for name, (ref, hyp) in PAIRS.items():
                    if "vlm" in (ref, hyp) and not row["has_vlm"]:
                        sc = {"cer": None, "wer": None, "ned": None}
                    else:
                        sc = text_scores(norm[v][ref], norm[v][hyp])
                    for m, val in sc.items():
                        row[f"{m}_{name}_{v}"] = val
            rows.append(row)
            texts_f.write(json.dumps({"doc_id": doc_id, "page_idx": page, **norm["keep"]}, ensure_ascii=False) + "\n")

            # word-level conf vs correctness (order-insensitive: word counts as right if GT still has it).
            # Pages where OCR and GT barely match (rotated page, partial GT) are skipped: they would mark right words wrong.
            if t is not None and row["cer_ocr_gt_loose"] is not None and row["cer_ocr_gt_loose"] < ev["conf_calib_max_cer"]:
                bag = Counter(norm["loose"]["gt"].split())
                for text, c in zip(t["text"], conf):
                    for w in normalize(text, "loose").split():
                        words.append((c, bag[w] <= 0))
                        bag[w] -= 1
        if i % 10 == 0 or i == len(docs):
            print(f"[{i}/{len(docs)}] {doc_id} | pages so far={len(rows)}", flush=True)
    texts_f.close()

    df = pd.DataFrame(rows)
    # require_b2 §3: gain = CER_OCR - CER_VLM per page (keep variant, both clipped at 1, same as the aggregates).
    # > 0: VLM reads this page better -> router label "needs VLM" (with a margin delta). NaN when a side is missing.
    df["gain_keep"] = df["cer_ocr_gt_keep"].astype(float).clip(upper=1) - df["cer_vlm_gt_keep"].astype(float).clip(upper=1)
    df.to_parquet(os.path.join(run_dir, "page_metrics.parquet"), index=False)

    # ---------------- aggregate ----------------
    def block(d):
        out = {}
        for v in VARIANTS:
            for name, (ref, _) in PAIRS.items():
                for m in ("cer", "wer", "ned"):
                    a = agg(d, f"{m}_{name}_{v}", f"len_{ref}_{v}")
                    if a and m != "cer":
                        a.pop("micro")  # stored lengths are in chars: micro only makes sense for CER
                    out[f"{m}_{name}_{v}"] = a
        return out

    def short(d, v="keep"):
        """Per-page mean of the main columns for one variant."""
        out = {}
        for m, name in [("cer", "ocr_gt"), ("cer", "vlm_gt"), ("cer", "ocr_vlm"), ("wer", "ocr_gt"), ("wer", "vlm_gt")]:
            a = agg(d, f"{m}_{name}_{v}", f"len_{PAIRS[name][0]}_{v}")
            out[f"{m}_{name}"] = a["mean"] if a else None
        return out

    tags = {t: df[df[t]] for t in ("tag_text_only", "tag_table", "tag_formula")}
    corr = df[["conf_mean", "conf_p10", "low_conf_ratio", "cer_ocr_gt_keep"]].dropna()
    both = df.dropna(subset=["cer_ocr_gt_keep", "cer_vlm_gt_keep"])
    gain = both["gain_keep"]
    thr_df, wrong_rate = conf_threshold_table(words, ev["conf_thresholds"]) if words else (pd.DataFrame(), None)
    thr_df.to_csv(os.path.join(run_dir, "conf_thresholds.csv"), index=False)

    metrics = {
        "run_id": args.run_id, "ocr_dir": ocr_dir, "split": args.split,
        "vlm_source": args.vlm_dir or "data/ohrbench/Qwen2.5-VL",
        "n_pages": len(df), "n_pages_with_vlm": int(df["has_vlm"].sum()), "n_pages_without_ocr": int((~df["has_ocr"]).sum()),
        "missing_docs": dict(missing),
        "note": "per-page mean/p50/p90 clipped at 1; micro = total edits / total reference chars",
        "overall": block(df),
        "by_domain": {d: short(g) for d, g in df.groupby("domain")},
        "by_tag": {t: {"n": len(g), **short(g)} for t, g in tags.items()},
        "formula_pages_drop_variant": short(df[df["tag_formula"]], "drop"),
        "conf_vs_cer_spearman": {c: round(float(corr[c].rank().corr(corr["cer_ocr_gt_keep"].rank())), 4)  # Pearson on ranks
                                 for c in ("conf_mean", "conf_p10", "low_conf_ratio")} if len(corr) > 2 else None,
        "router_labels": {"n_pages": len(both), "gain_mean": round(float(gain.mean()), 4),
                          "share_need_vlm": {str(dl): round(float((gain > dl).mean()), 4) for dl in ev["router_deltas"]}},
        "word_conf_calibration": {"n_words": len(words), "wrong_rate": wrong_rate,
                                  "max_page_cer": ev["conf_calib_max_cer"], "table": thr_df.to_dict("records")},
    }
    json.dump(metrics, open(os.path.join(run_dir, "text_metrics.json"), "w"), indent=2)

    # ---------------- print summary ----------------
    pd.set_option("display.width", 160)
    print(f"\npages={len(df)} (with VLM: {metrics['n_pages_with_vlm']}, no OCR: {metrics['n_pages_without_ocr']}) | missing={ {k: len(v) for k, v in missing.items()} }")
    ov = pd.DataFrame({v: {n: (metrics["overall"][f"cer_{n}_{v}"] or {}).get("mean") for n in PAIRS} for v in VARIANTS})
    print("\nCER mean by normalization variant:\n" + ov.round(3).to_string())
    print("\nkeep variant, by domain:\n" + pd.DataFrame(metrics["by_domain"]).T.round(3).to_string())
    print("\nkeep variant, by page type:\n" + pd.DataFrame(metrics["by_tag"]).T.round(3).to_string())
    print("\nSpearman(conf, CER_ocr):", metrics["conf_vs_cer_spearman"])
    print("router: share of pages with CER_ocr - CER_vlm > delta:", metrics["router_labels"]["share_need_vlm"])
    if len(thr_df):
        print(f"\nword conf calibration ({len(words)} words, wrong rate {wrong_rate}):\n" + thr_df.to_string(index=False))
    print(f"\nSaved to {run_dir}")


if __name__ == "__main__":
    main()
