import os
import sys
import shutil
from typing import Dict, Any, List
from PIL import Image
import pytesseract

# Auto-locate tesseract binary in conda env if not in system PATH
if shutil.which("tesseract") is None:
    tess_bin = os.path.join(sys.prefix, "bin", "tesseract")
    if os.path.exists(tess_bin):
        pytesseract.pytesseract.tesseract_cmd = tess_bin

def get_tesseract_version() -> str:
    # Read from the binary so the cache key reflects what actually ran
    return str(pytesseract.get_tesseract_version()).split()[0]

def ocr_page(
    image_path: str,
    doc_id: str,
    page_idx: int,
    token_start_idx: int = 0,
    lang: str = "eng",
    psm: int = 3,
    min_conf: float = 0.0,
) -> Dict[str, Any]:
    """
    Run Tesseract OCR on a single page image.
    Extracts token-level metadata matching require_b1.md Section 3.1:
      - doc_id, page_idx, token_idx
      - text, conf [0..1]
      - bbox [x0, y0, x1, y1]
      - block_id, line_id, reading_order
      - char_start, char_end
    
    Returns:
      dict with:
        - tokens: list of token dicts
        - page_text: merged text of the page
        - next_token_idx: updated token index for sequential doc ordering
    """
    engine_ver = get_tesseract_version()
    img = Image.open(image_path)
    
    config = f"--psm {psm}"
    data = pytesseract.image_to_data(img, lang=lang, config=config, output_type=pytesseract.Output.DICT)
    
    tokens: List[Dict[str, Any]] = []
    current_token_idx = token_start_idx
    reading_order = 0
    char_offset = 0
    words_text: List[str] = []
    
    n_boxes = len(data["text"])
    for i in range(n_boxes):
        w = data["text"][i].strip()
        conf = float(data["conf"][i])
        
        # Tesseract returns -1 for block/paragraph/line boxes; drop them and empty strings
        if conf >= min_conf and w:
            w_len = len(w)
            # Normalize confidence to [0, 1]
            norm_conf = max(0.0, min(1.0, conf / 100.0))
            
            bbox = [
                int(data["left"][i]),
                int(data["top"][i]),
                int(data["left"][i] + data["width"][i]),
                int(data["top"][i] + data["height"][i]),
            ]
            
            # Character offsets in the merged page text
            c_start = char_offset
            c_end = char_offset + w_len
            
            tokens.append({
                "doc_id": doc_id,
                "page_idx": page_idx,
                "token_idx": current_token_idx,
                "text": w,
                "conf": round(norm_conf, 4),
                "bbox": bbox,
                "block_id": int(data["block_num"][i]),
                "line_id": int(data["line_num"][i]),
                "reading_order": reading_order,
                "char_start": c_start,
                "char_end": c_end,
                "engine": "tesseract",
                "engine_version": engine_ver,
            })
            
            words_text.append(w)
            current_token_idx += 1
            reading_order += 1
            char_offset = c_end + 1  # +1 for space between words
            
    page_text = " ".join(words_text)
    
    return {
        "tokens": tokens,
        "page_text": page_text,
        "next_token_idx": current_token_idx,
    }

def _ocr_worker(args):
    image_path, doc_id, page_idx, lang, psm, min_conf = args
    return ocr_page(image_path, doc_id, page_idx, token_start_idx=0, lang=lang, psm=psm, min_conf=min_conf)

def ocr_document_pages_parallel(
    pages_meta: List[Dict[str, Any]],
    doc_id: str,
    lang: str = "eng",
    psm: int = 3,
    max_workers: int = 16,
    min_conf: float = 0.0,
) -> List[Dict[str, Any]]:
    """
    Run Tesseract OCR across pages in parallel using ProcessPoolExecutor.
    Automatically re-indexes token_idx sequentially across the document.
    """
    from concurrent.futures import ProcessPoolExecutor
    
    args_list = [
        (p["image_path"], doc_id, p["page_idx"], lang, psm, min_conf)
        for p in pages_meta
    ]
    
    # Sort pages by page_idx
    args_list.sort(key=lambda x: x[2])
    
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        results = list(executor.map(_ocr_worker, args_list))
        
    all_tokens = []
    cur_token_idx = 0
    for res in results:
        for t in res["tokens"]:
            t["token_idx"] = cur_token_idx
            cur_token_idx += 1
            all_tokens.append(t)
            
    return all_tokens

