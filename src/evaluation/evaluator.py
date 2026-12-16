import re
import string
import numpy as np
from collections import Counter
from typing import List, Dict, Any, Optional

def normalize_text(s: str) -> str:
    """Normalize text for EM and F1 evaluation."""
    s = str(s).lower()
    s = "".join(ch for ch in s if ch not in string.punctuation)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())

def strip_markup(s: str) -> str:
    """Remove LaTeX/Markdown markup used in OHR-Bench evidence so it can be compared to plain OCR text."""
    s = str(s)
    s = re.sub(r"\\(multirow|multicolumn)\{[^}]*\}\{[^}]*\}", " ", s)
    s = re.sub(r"\\[a-zA-Z]+\*?", " ", s)      # \textbf, \frac, \neg ... (keep their {content})
    s = re.sub(r"[{}$&|^_~\\#*`]", " ", s)       # math/table/markdown symbols
    return s

def _words(s: str) -> List[str]:
    return normalize_text(strip_markup(s)).split()

def evidence_in_text(evidence: str, text: str, threshold: float = 0.8) -> bool:
    """True if >= threshold of evidence words appear in text (short evidence: exact phrase)."""
    ev = _words(evidence)
    if not ev:
        return False
    tx = _words(text)
    if len(ev) < 3:
        return " ".join(ev) in " ".join(tx)
    tx_set = set(tx)
    return sum(w in tx_set for w in ev) / len(ev) >= threshold

def gold_ranks(retrieved: List[Dict[str, Any]], evidence: str, evidence_page: Optional[int],
               threshold: float = 0.8) -> Dict[str, Optional[int]]:
    """1-based rank of the first retrieved chunk that hits the gold page / gold evidence."""
    page_rank = ev_rank = None
    for rank, c in enumerate(retrieved, start=1):
        if page_rank is None and evidence_page is not None and evidence_page in c["pages"]:
            page_rank = rank
        if ev_rank is None and evidence and evidence_in_text(evidence, c.get("text", ""), threshold):
            ev_rank = rank
    return {"page_rank": page_rank, "evidence_rank": ev_rank}

def recall_mrr(ranks: List[Optional[int]], ks: List[int]) -> Dict[str, float]:
    """Recall@k and MRR@k from a list of 1-based ranks (None = not found)."""
    n = max(1, len(ranks))
    out = {}
    for k in ks:
        out[f"recall@{k}"] = round(sum(r is not None and r <= k for r in ranks) / n, 4)
        out[f"mrr@{k}"] = round(sum(1.0 / r for r in ranks if r is not None and r <= k) / n, 4)
    return out

def compute_percentiles(values: List[float]) -> Dict[str, float]:
    """Calculate mean, p50, and p95 for latency / metrics."""
    if not values:
        return {"mean": 0.0, "p50": 0.0, "p95": 0.0}
    arr = np.array(values, dtype=np.float32)
    return {
        "mean": float(np.round(np.mean(arr), 4)),
        "p50": float(np.round(np.percentile(arr, 50), 4)),
        "p95": float(np.round(np.percentile(arr, 95), 4)),
    }
