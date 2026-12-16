"""B1/B2 error analysis: WHY a page has high CER, for OCR and for VLM (closes require_b2 §4).

CER mixes two things: wrong/missing characters and a different reading order. To separate them, each page also
gets an ORDER-INSENSITIVE word-bag score vs GT:
  recall    = share of GT words that the hypothesis contains (multiset)   -> low = content missing
  precision = share of hypothesis words that are in GT                     -> low = noise / invented text
If recall and precision are both high but CER is high, the words are right and only the order differs.

Per page and system (ocr, vlm), when CER > BAD:
  loop       VLM only: output hit max_tokens or repeats (underscores, empty table rows, repeated lines)
  omission   recall < 0.7, precision >= 0.8  -> stopped early / skipped regions, what is there is right
  order      recall >= 0.8, precision >= 0.8 -> same words, different reading order (CER inflated)
  noise      precision < 0.8                 -> garbled, invented or extra text
  mixed      anything else
A page is "gt_suspect" when OCR and VLM agree with each other (CER_ocr_vlm < 0.2) but both are far from GT.

  .miniforge/envs/paddle/bin/python pipelines/analyze_b2_errors.py
Writes runs/b2_dev200_v2_text/error_analysis.parquet and error_summary.json.
"""
import json
import os
import re
from collections import Counter

import pandas as pd

RUN = "runs/b2_dev200_v2_text"
VLM_DIR = "data/vlm/Qwen2.5-VL-7B-Instruct_ff44cf483b"
FLAGS = "runs/b2_dev200_v2/vlm_pages.jsonl"
BAD = 0.2

WORD = re.compile(r"[a-z0-9]+")


def bag(s):
    return Counter(WORD.findall((s or "").lower()))


def pr(hyp, ref):
    h, r = bag(hyp), bag(ref)
    inter = sum((h & r).values())
    return (inter / max(1, sum(h.values())), inter / max(1, sum(r.values())))


def loop_signals(raw):
    raw = raw or ""
    lines = [l.strip() for l in raw.splitlines() if l.strip()]
    top = Counter(lines).most_common(1)
    return {
        "underscore_run": max((len(m) for m in re.findall(r"(?:\\?_){20,}", raw)), default=0),
        "empty_table_rows": sum(1 for l in lines if re.fullmatch(r"\|(\s*\|)+", l)),
        "top_line_share": round(top[0][1] / len(lines), 3) if lines and top[0][1] >= 5 else 0.0,
    }


def classify(cer, p, r, is_loop):
    if cer is None or cer <= BAD:
        return "ok"
    if is_loop:
        return "loop"
    if p >= 0.8 and r >= 0.8:
        return "order"
    if p >= 0.8 and r < 0.7:
        return "omission"
    if p < 0.8:
        return "noise"
    return "mixed"


def main():
    pm = pd.read_parquet(os.path.join(RUN, "page_metrics.parquet"))
    texts = {(t["doc_id"], t["page_idx"]): t for t in map(json.loads, open(os.path.join(RUN, "page_texts.jsonl")))}
    fl = pd.DataFrame([json.loads(l) for l in open(FLAGS)])[["doc_id", "page_idx", "finish_reason", "n_output_tokens",
                                                             "is_truncated", "is_repetitive"]]
    raw = {}
    for f in os.listdir(VLM_DIR):
        if f.endswith(".parquet"):
            for r in pd.read_parquet(os.path.join(VLM_DIR, f), columns=["doc_id", "page_idx", "raw_text"]).itertuples():
                raw[(r.doc_id, r.page_idx)] = r.raw_text
    df = pm.merge(fl, on=["doc_id", "page_idx"], how="left")

    rows = []
    for r in df.itertuples():
        t = texts[(r.doc_id, r.page_idx)]
        gt, ocr, vlm = t.get("gt", ""), t.get("ocr", ""), t.get("vlm", "")
        po, ro = pr(ocr, gt)
        pv, rv = pr(vlm, gt)
        ls = loop_signals(raw.get((r.doc_id, r.page_idx)))
        is_loop = bool(r.is_truncated) or bool(r.is_repetitive)
        loop_kind = ("underscores" if ls["underscore_run"] >= 200 else "empty_table_rows" if ls["empty_table_rows"] >= 20
                     else "repeated_lines" if ls["top_line_share"] >= 0.2 else "long_page_or_other") if is_loop else None
        rows.append({
            "doc_id": r.doc_id, "page_idx": r.page_idx, "domain": r.domain,
            "tag_table": r.tag_table, "tag_formula": r.tag_formula,
            "cer_ocr": r.cer_ocr_gt_keep, "cer_vlm": r.cer_vlm_gt_keep, "cer_ocr_vlm": r.cer_ocr_vlm_keep, "gain": r.gain_keep,
            "len_gt": len(gt), "len_ratio_ocr": round(len(ocr) / max(1, len(gt)), 3), "len_ratio_vlm": round(len(vlm) / max(1, len(gt)), 3),
            "p_ocr": round(po, 3), "r_ocr": round(ro, 3), "p_vlm": round(pv, 3), "r_vlm": round(rv, 3),
            "finish": r.finish_reason, "n_out": r.n_output_tokens, "loop_kind": loop_kind, **ls,
            "cause_ocr": classify(r.cer_ocr_gt_keep, po, ro, False),
            "cause_vlm": classify(r.cer_vlm_gt_keep, pv, rv, is_loop),
            "gt_suspect": bool(r.cer_ocr_vlm_keep is not None and r.cer_ocr_vlm_keep < 0.2
                               and min(r.cer_ocr_gt_keep, r.cer_vlm_gt_keep) > 0.3),
        })
    ea = pd.DataFrame(rows)
    ea.to_parquet(os.path.join(RUN, "error_analysis.parquet"), index=False)

    def counts(col, d=ea):
        return d[col].value_counts().to_dict()

    bad_v, bad_o = ea[ea.cause_vlm != "ok"], ea[ea.cause_ocr != "ok"]
    wins_ocr = ea[ea.gain < -0.05]
    wins_vlm = ea[ea.gain > 0.05]
    summary = {
        "n_pages": len(ea), "bad_threshold_cer": BAD,
        "vlm_cause_counts": counts("cause_vlm"), "ocr_cause_counts": counts("cause_ocr"),
        "vlm_loop_kind": counts("loop_kind", ea[ea.loop_kind.notna()]),
        "vlm_loop_finish": counts("finish", ea[ea.loop_kind.notna()]),
        "gt_suspect_pages": int(ea.gt_suspect.sum()),
        "gt_suspect_by_domain": counts("domain", ea[ea.gt_suspect]),
        "ocr_wins_gt005_cause_vlm": counts("cause_vlm", wins_ocr),
        "vlm_wins_gt005_cause_ocr": counts("cause_ocr", wins_vlm),
        "bag_scores_mean": {s: {"precision": round(ea[f"p_{s}"].mean(), 3), "recall": round(ea[f"r_{s}"].mean(), 3)} for s in ("ocr", "vlm")},
        "by_domain": ea.groupby("domain").agg(
            n=("doc_id", "size"), cer_ocr=("cer_ocr", "mean"), cer_vlm=("cer_vlm", "mean"),
            r_ocr=("r_ocr", "mean"), r_vlm=("r_vlm", "mean"), p_ocr=("p_ocr", "mean"), p_vlm=("p_vlm", "mean"),
            cer_ocr_vlm=("cer_ocr_vlm", "mean")).round(3).to_dict(orient="index"),
        "vlm_cause_by_domain": pd.crosstab(bad_v.domain, bad_v.cause_vlm).to_dict(orient="index"),
        "ocr_cause_by_domain": pd.crosstab(bad_o.domain, bad_o.cause_ocr).to_dict(orient="index"),
        "vlm_cause_by_tag": {t: counts("cause_vlm", bad_v[bad_v[t]]) for t in ("tag_table", "tag_formula")},
        "loop_pages_omission_before_loop_recall_mean": round(ea[ea.loop_kind.notna()].r_vlm.mean(), 3),
    }
    json.dump(summary, open(os.path.join(RUN, "error_summary.json"), "w"), indent=2, default=str)
    print(json.dumps(summary, indent=2, default=str))
    cols = ["doc_id", "page_idx", "domain", "cer_ocr", "cer_vlm", "p_ocr", "r_ocr", "p_vlm", "r_vlm", "len_ratio_vlm", "finish", "cause_vlm", "loop_kind"]
    print("\nOCR WINS (gain < -0.3):")
    print(ea[ea.gain < -0.3].sort_values("gain")[cols].round(2).to_string(index=False))
    print("\nNEWS:")
    print(ea[ea.domain == "news"][cols + ["cause_ocr", "gt_suspect", "cer_ocr_vlm"]].round(2).to_string(index=False))
    print("\nLOOP pages:")
    print(ea[ea.loop_kind.notna()][cols + ["underscore_run", "empty_table_rows", "top_line_share"]].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
