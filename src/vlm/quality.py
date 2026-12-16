"""Quality flags for one VLM page output (require_b2 section 4: truncation, endless repetition, model commentary).

Flags only: flagged pages stay in the table. Thresholds come from configs/b2_config.yaml (quality).
"""
import re
from collections import Counter
from typing import Any, Dict, Optional

_TABLE_RULE = re.compile(r"^[\s|:\-+=]*$")  # "| --- | --- |", "-----": legitimately repeated, not counted


def repetition_stats(text: str, ngram: int) -> Dict[str, float]:
    words = text.split()
    grams = [tuple(words[i:i + ngram]) for i in range(len(words) - ngram + 1)]
    repeat_ratio = 1 - len(set(grams)) / len(grams) if grams else 0.0
    lines = [l.strip() for l in text.splitlines() if l.strip() and not _TABLE_RULE.match(l)]
    max_line_repeats = max(Counter(lines).values()) if lines else 0
    return {"repeat_ratio": round(repeat_ratio, 4), "max_line_repeats": int(max_line_repeats), "n_words": len(words)}


def quality_flags(raw_text: Optional[str], finish_reason: Optional[str], status: str, qcfg: Dict[str, Any]) -> Dict[str, Any]:
    text = raw_text or ""
    rep = repetition_stats(text, qcfg["repetition"]["ngram"])
    head = text.lstrip()[:200].lower()
    flags = {
        "is_error": status != "ok",
        "is_empty": status == "ok" and not text.strip(),
        "is_truncated": finish_reason in qcfg["truncated_finish_reasons"],
        "is_repetitive": (rep["n_words"] >= qcfg["repetition"]["min_words"]
                          and rep["repeat_ratio"] > qcfg["repetition"]["max_repeat_ratio"])
                         or rep["max_line_repeats"] > qcfg["repetition"]["max_line_repeats"],
        "has_preamble": any(re.search(p, head) for p in qcfg["preamble_patterns"]),
        **rep,
    }
    flags["is_flagged"] = any(flags[k] for k in ("is_error", "is_empty", "is_truncated", "is_repetitive", "has_preamble"))
    return flags
