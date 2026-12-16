import numpy as np
from typing import List, Dict, Any, Optional

def compute_conf_stats(confs: List[float], low_threshold: float) -> Dict[str, float]:
    """Calculate confidence statistics for a chunk (used by Router in Phase 2)."""
    if not confs:
        return {"min": 0.0, "mean": 0.0, "p10": 0.0, "low_conf_ratio": 1.0}
    
    arr = np.array(confs, dtype=np.float32)
    return {
        "min": float(np.round(np.min(arr), 4)),
        "mean": float(np.round(np.mean(arr), 4)),
        "p10": float(np.round(np.percentile(arr, 10), 4)),
        "low_conf_ratio": float(np.round(np.mean(arr < low_threshold), 4)),
    }

def chunk_document_tokens(
    tokens: List[Dict[str, Any]],
    doc_id: str,
    chunk_size: int = 512,
    overlap: int = 64,
    cross_page: bool = False,
    low_conf_threshold: float = 0.9,
) -> List[Dict[str, Any]]:
    """
    Chunk OCR words with reverse mapping to token indices and confidence stats.
    Window size is counted in OCR words (n_words). char_start/char_end are offsets
    in the merged text of the PAGE (OCR char offsets restart at 0 on each page).
    """
    if not tokens:
        return []
    
    chunks: List[Dict[str, Any]] = []
    chunk_counter = 0
    step = max(1, chunk_size - overlap)
    
    if not cross_page:
        # Group tokens by page_idx to strictly enforce no cross-page boundary
        pages_dict: Dict[int, List[Dict[str, Any]]] = {}
        for t in tokens:
            pages_dict.setdefault(t["page_idx"], []).append(t)
            
        for page_idx in sorted(pages_dict.keys()):
            page_tokens = pages_dict[page_idx]
            n = len(page_tokens)
            
            for i in range(0, n, step):
                window = page_tokens[i : i + chunk_size]
                if not window:
                    continue
                
                t_start = window[0]["token_idx"]
                t_end = window[-1]["token_idx"] + 1
                c_start = window[0]["char_start"]
                c_end = window[-1]["char_end"]
                
                confs = [t["conf"] for t in window]
                chunk_text_str = " ".join(t["text"] for t in window)
                
                chunks.append({
                    "chunk_id": f"c_{doc_id.replace('/', '_')}_{chunk_counter}",
                    "doc_id": doc_id,
                    "pages": [page_idx],
                    "text": chunk_text_str,
                    "token_start": t_start,
                    "token_end": t_end,
                    "char_start": c_start,
                    "char_end": c_end,
                    "n_words": len(window),
                    "chunk_conf_stats": compute_conf_stats(confs, low_conf_threshold),
                })
                chunk_counter += 1
                
                if i + chunk_size >= n:
                    break
    else:
        # Cross-page chunking
        n = len(tokens)
        for i in range(0, n, step):
            window = tokens[i : i + chunk_size]
            if not window:
                continue
                
            pages_covered = sorted(list(set(t["page_idx"] for t in window)))
            t_start = window[0]["token_idx"]
            t_end = window[-1]["token_idx"] + 1
            
            confs = [t["conf"] for t in window]
            chunk_text_str = " ".join(t["text"] for t in window)
            
            chunks.append({
                "chunk_id": f"c_{doc_id.replace('/', '_')}_{chunk_counter}",
                "doc_id": doc_id,
                "pages": pages_covered,
                "text": chunk_text_str,
                "token_start": t_start,
                "token_end": t_end,
                "char_start": window[0]["char_start"],
                "char_end": window[-1]["char_end"],
                "n_words": len(window),
                "chunk_conf_stats": compute_conf_stats(confs, low_conf_threshold),
            })
            chunk_counter += 1
            
            if i + chunk_size >= n:
                break
                
    return chunks

def verify_chunk_mapping(
    chunk: Dict[str, Any],
    doc_tokens: List[Dict[str, Any]]
) -> bool:
    t_start = chunk["token_start"]
    t_end = chunk["token_end"]

    matched_tokens = sorted(
        [
            t for t in doc_tokens
            if t_start <= t["token_idx"] < t_end
        ],
        key=lambda t: t["token_idx"]
    )

    # 1. Check token count
    expected_count = t_end - t_start

    if len(matched_tokens) != expected_count:
        return False

    # 2. Check token index continuity
    indices = [t["token_idx"] for t in matched_tokens]

    if indices != list(range(t_start, t_end)):
        return False

    # 3. Check reconstructed text
    reconstructed_text = " ".join(
        t["text"] for t in matched_tokens
    )

    return reconstructed_text == chunk["text"]
