"""PaddleOCR runner producing the same 13-field token schema as tesseract_runner.

Word-level conf: Paddle only reports one score per text line (mean of CTC char probs).
We hook paddlex to keep the per-char probs and turn them into per-word conf:
  1. BaseRecLabelDecode.decode  -> append per-char probs to the word-box info of each line
  2. ocr pipeline's cal_ocr_word_box -> split the line on whitespace into words,
     conf = mean char prob of the word, bbox = CTC columns of the word mapped onto the line box
  3. CTCLabelDecode.__call__ -> same logic, only skips a large array copy (speed)
"""
import os
import warnings
from typing import Any, Dict, List

# models are already downloaded: skip the slow connectivity check to the model hosters
os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
# harmless: lang is ignored because model names are given; ccache only matters for compiling paddle
warnings.filterwarnings("ignore", message=".*`lang` and `ocr_version` will be ignored.*")
warnings.filterwarnings("ignore", message=".*No ccache found.*")

import numpy as np
import paddleocr
import paddlex
from paddleocr import PaddleOCR
from paddlex.inference.models.text_recognition import processors as _rec_proc
from paddlex.inference.pipelines.ocr import pipeline as _ocr_pipe

from src.ocr.reading_order import reading_order

_orig_decode = _rec_proc.BaseRecLabelDecode.decode


def _decode_keep_char_probs(self, text_index, text_prob=None, is_remove_duplicate=False, return_word_box=False):
    out = _orig_decode(self, text_index, text_prob, is_remove_duplicate, return_word_box)
    if return_word_box and text_prob is not None:
        for b, rec in enumerate(out):
            cols = [c for wc in rec[2][2] for c in wc]  # CTC column of every char in the line text
            rec[2].append(text_prob[b][cols].tolist())
    return out


def _line_to_words(rec_str, box, rec_word_info):
    """Replacement for paddlex cal_ocr_word_box. Returns (word dicts, word polygons)."""
    col_num, _, word_col_list, _, probs = rec_word_info
    cols = [c for wc in word_col_list for c in wc]
    box = np.asarray(box)
    x0, y0 = box[:, 0].min(), box[:, 1].min()
    x1, y1 = box[:, 0].max(), box[:, 1].max()
    vertical = (y1 - y0) > 1.5 * (x1 - x0)  # same rule paddlex uses to rotate the crop
    start, size = (y0, y1 - y0) if vertical else (x0, x1 - x0)
    cell = size / max(col_num, 1)

    words, polys, cur = [], [], []
    for item in list(zip(rec_str, cols, probs)) + [(" ", None, None)]:
        if not item[0].isspace():
            cur.append(item)
            continue
        if cur:
            # chars predicted in the batch padding (col >= col_num) would land past the line end: clamp
            end = start + size
            b = int(min(start + (cur[-1][1] + 1) * cell, end))
            a = int(min(start + cur[0][1] * cell, b))
            bb = [int(x0), a, int(x1), b] if vertical else [a, int(y0), b, int(y1)]
            words.append({"text": "".join(c[0] for c in cur),
                          "conf": float(np.mean([c[2] for c in cur])), "bbox": bb})
            polys.append(((bb[0], bb[1]), (bb[2], bb[1]), (bb[2], bb[3]), (bb[0], bb[3])))
            cur = []
    return words, polys


def _ctc_call_no_copy(self, pred, return_word_box=False, **kwargs):
    """Same as paddlex CTCLabelDecode.__call__ but np.asarray instead of np.array:
    the PP-OCRv6 rec output is (batch, T, 18.7k vocab) and the copy dominated runtime."""
    preds = np.asarray(pred[0])
    text = self.decode(preds.argmax(axis=-1), preds.max(axis=-1),
                       is_remove_duplicate=True, return_word_box=return_word_box)
    if return_word_box:
        for rec_idx, rec in enumerate(text):
            rec[2][0] = rec[2][0] * (kwargs["wh_ratio_list"][rec_idx] / kwargs["max_wh_ratio"])
    texts = [t[0] if len(t) <= 2 else (t[0], t[2]) for t in text]
    return texts, [t[1] for t in text]


_rec_proc.BaseRecLabelDecode.decode = _decode_keep_char_probs
_rec_proc.CTCLabelDecode.__call__ = _ctc_call_no_copy
_ocr_pipe.cal_ocr_word_box = _line_to_words


def get_paddle_version() -> str:
    return f"paddleocr{paddleocr.__version__}-paddlex{paddlex.__version__}"


def build_paddle_ocr(ocr_cfg: Dict[str, Any]) -> PaddleOCR:
    kwargs = dict(
        lang=ocr_cfg["lang"],
        device=ocr_cfg.get("device"),  # e.g. "gpu:0", "cpu"; None = paddle default
        text_detection_model_name=ocr_cfg["det_model"],
        text_recognition_model_name=ocr_cfg["rec_model"],
        # keep bboxes in original page-image coordinates
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False,
        return_word_box=True,
        text_rec_score_thresh=ocr_cfg["min_conf"],
    )
    for k in ("text_det_limit_side_len", "text_det_limit_type"):
        if ocr_cfg.get(k) is not None:
            kwargs[k] = ocr_cfg[k]
    return PaddleOCR(**kwargs)


LINE_SPLIT_GAP = 1.5  # split a detected line where the gap between two words > this x line height


def _split_wide_gaps(text, score, words, box):
    """Paddle's detector sometimes merges a short line of the left column with the line of the
    right column at the same height. Split such lines on big word gaps so XY-cut sees the gutter."""
    h = max(1, box[3] - box[1])
    parts, cur = [], words[:1]
    for prev, w in zip(words, words[1:]):
        if w["bbox"][0] - prev["bbox"][2] > LINE_SPLIT_GAP * h:
            parts.append(cur)
            cur = []
        cur.append(w)
    if cur:
        parts.append(cur)
    if len(parts) <= 1:
        return [(text, score, words, box)]
    return [(" ".join(w["text"] for w in p), score, p,
             [min(w["bbox"][0] for w in p), box[1], max(w["bbox"][2] for w in p), box[3]]) for p in parts]


def ordered_lines(res) -> List[Dict[str, Any]]:
    """Lines of one Paddle page result in reading order (XY-cut), with block_id."""
    lines = []
    for text, score, words, box in zip(res["rec_texts"], res["rec_scores"], res["text_word"], res["rec_boxes"]):
        lines += _split_wide_gaps(text, float(score), words, [int(v) for v in box])
    if not lines:
        return []
    order = reading_order([l[3] for l in lines])
    return [{"block_id": bid, "text": lines[i][0], "score": lines[i][1], "bbox": lines[i][3], "words": lines[i][2]}
            for i, bid in order]


def ocr_document_pages_paddle(pages_meta: List[Dict[str, Any]], doc_id: str, ocr: PaddleOCR) -> List[Dict[str, Any]]:
    engine_ver = get_paddle_version()
    pages = sorted(pages_meta, key=lambda p: p["page_idx"])
    results = ocr.predict([p["image_path"] for p in pages])

    tokens: List[Dict[str, Any]] = []
    for page, res in zip(pages, results):
        reading_idx, char_offset = 0, 0
        for line_id, line in enumerate(ordered_lines(res)):
            for w in line["words"]:
                tokens.append({
                    "doc_id": doc_id,
                    "page_idx": page["page_idx"],
                    "token_idx": len(tokens),
                    "text": w["text"],
                    "conf": round(w["conf"], 4),
                    "bbox": w["bbox"],
                    "block_id": line["block_id"],
                    "line_id": line_id,
                    "reading_order": reading_idx,
                    "char_start": char_offset,
                    "char_end": char_offset + len(w["text"]),
                    "engine": "paddleocr",
                    "engine_version": engine_ver,
                })
                reading_idx += 1
                char_offset += len(w["text"]) + 1
    return tokens
