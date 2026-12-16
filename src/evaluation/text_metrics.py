"""Page-level text metrics (require_b1 2.6-2.7): one normalization for OCR, VLM and GT, then CER/WER/NED.

Normalization variants:
  keep  - markup removed, formula symbols kept as plain text, case and punctuation kept
  drop  - same, but formula content removed ($..$, $$..$$, \\(..\\), \\[..\\], equation envs)
  loose - keep + lowercase + punctuation removed
"""
import re
import string
import unicodedata
from typing import Dict

from rapidfuzz.distance import Levenshtein

VARIANTS = ("keep", "drop", "loose")

_FORMULA = re.compile(r"(?<!\\)\$\$.+?(?<!\\)\$\$|(?<!\\)\$(?=\S)[^$\n]+?(?<=\S)(?<!\\)\$"  # $$..$$, $..$ (not "$5 and $3")
                      r"|\\\(.+?\\\)|\\\[.+?\\\]"
                      r"|\\begin\{(equation|align|gather|multline|eqnarray)\*?\}.+?\\end\{\1\*?\}", re.S)
_PUNCT = str.maketrans({c: " " for c in string.punctuation})
# OHR-Bench GT also wraps plain numbers / symbols in $..$ ($91-1646860$, $\triangle$): only spans with real math count
_MATH = re.compile(r"[=^_]|\\(frac|sqrt|sum|int|prod|lim|cdot|times|div|pm|leq|geq|neq|approx|in|subset|alpha|beta|gamma"
                   r"|delta|epsilon|theta|lambda|mu|sigma|pi|omega|partial|infty|nabla|mathbf|mathrm|mathcal|left|right)\b")


def _math_spans(s: str):
    return [m for m in _FORMULA.finditer(s) if m.group(0).startswith("\\begin") or _MATH.search(m.group(0))]


def _strip_markup(s: str) -> str:
    s = re.sub(r"<[^>]+>", " ", s)                                          # html tags
    s = re.sub(r"!\[[^\]]*\]\([^)]*\)", " ", s)                              # md images
    s = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", s)                           # md links -> text
    s = re.sub(r"\\begin\{tabular\}\{[^}]*\}|\\(begin|end)\{[^}]*\}", " ", s)  # env names + column spec
    s = re.sub(r"\\(multirow|multicolumn)(\[[^\]]*\])?\{[^}]*\}\{[^}]*\}", " ", s)
    s = re.sub(r"\\(hline|cline\{[^}]*\}|toprule|midrule|bottomrule)", " ", s)
    s = s.replace("\\\\", " ").replace("&", " ")                            # table row / cell separators
    s = re.sub(r"\\[a-zA-Z]+\*?", " ", s)                                   # \textbf, \frac ... keep {content}
    s = re.sub(r"^\s*\|?\s*:?-{3,}.*$", " ", s, flags=re.M)                 # md table rule / hr
    s = re.sub(r"[{}$|^_~\\#*`]", " ", s)                                    # leftover markup symbols
    return s


def normalize(s: str, variant: str = "keep") -> str:
    s = unicodedata.normalize("NFKC", str(s or ""))
    if variant == "drop":
        for m in reversed(_math_spans(s)):
            s = s[:m.start()] + " " + s[m.end():]
    s = _strip_markup(s)
    if variant == "loose":
        s = s.lower().translate(_PUNCT)
    return " ".join(s.split())


def page_tags(gt_raw: str) -> Dict[str, bool]:
    """Page type from GT markup; a page can be table and formula at once."""
    table = "\\begin{tabular}" in gt_raw or "<table" in gt_raw or bool(re.search(r"^\s*\|.*\|.*\|", gt_raw, re.M))
    formula = bool(_math_spans(gt_raw))
    return {"tag_table": table, "tag_formula": formula, "tag_text_only": not (table or formula)}


def text_scores(ref: str, hyp: str) -> Dict[str, float]:
    """ref/hyp already normalized. CER/WER = edits / len(ref) (not clipped), NED = edits / max(len)."""
    if not ref:
        return {"cer": None, "wer": None, "ned": None}
    c = Levenshtein.distance(ref, hyp)
    rw, hw = ref.split(), hyp.split()
    w = Levenshtein.distance(rw, hw)
    return {"cer": c / len(ref), "wer": w / max(len(rw), 1), "ned": c / max(len(ref), len(hyp))}
