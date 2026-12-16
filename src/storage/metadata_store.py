import os
import hashlib
import json
from typing import List, Dict, Any, Optional
import pandas as pd

def compute_config_hash(config_subset: Dict[str, Any]) -> str:
    """Generate deterministic MD5 hash for configuration parameters to invalidate cache on changes."""
    cfg_str = json.dumps(config_subset, sort_keys=True)
    return hashlib.md5(cfg_str.encode("utf-8")).hexdigest()[:10]

def get_ocr_parquet_path(doc_id: str, base_dir: str, cfg_hash: str, engine: str = "tesseract") -> str:
    safe_doc_id = doc_id.replace("/", "_")
    folder = os.path.join(base_dir, f"{engine}_{cfg_hash}")
    os.makedirs(folder, exist_ok=True)
    return os.path.join(folder, f"{safe_doc_id}.parquet")

def file_sha256(path: str, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()

def _meta_path(parquet_path: str) -> str:
    return parquet_path.replace(".parquet", ".meta.json")

def save_ocr_tokens(tokens: List[Dict[str, Any]], doc_id: str, base_dir: str = "data/ocr",
                    cfg_hash: str = "default", file_hash: Optional[str] = None,
                    engine: str = "tesseract") -> str:
    """Save token-level OCR data to Parquet + sidecar with the source PDF hash."""
    path = get_ocr_parquet_path(doc_id, base_dir, cfg_hash, engine)
    pd.DataFrame(tokens).to_parquet(path, index=False)
    with open(_meta_path(path), "w") as f:
        json.dump({"doc_id": doc_id, "file_sha256": file_hash, "n_tokens": len(tokens)}, f)
    return path

def load_ocr_tokens(doc_id: str, base_dir: str = "data/ocr", cfg_hash: str = "default",
                    file_hash: Optional[str] = None, engine: str = "tesseract") -> Optional[List[Dict[str, Any]]]:
    """Load cached OCR tokens. Returns None if missing or the source PDF changed."""
    path = get_ocr_parquet_path(doc_id, base_dir, cfg_hash, engine)
    if not os.path.exists(path):
        return None
    if file_hash is not None:
        meta_p = _meta_path(path)
        if not os.path.exists(meta_p) or json.load(open(meta_p)).get("file_sha256") != file_hash:
            return None
    df = pd.read_parquet(path)
    return df.to_dict(orient="records")

def get_chunks_parquet_path(doc_id: str, base_dir: str = "data/chunks", cfg_hash: str = "default") -> str:
    safe_doc_id = doc_id.replace("/", "_")
    folder = os.path.join(base_dir, f"chunk_{cfg_hash}")
    os.makedirs(folder, exist_ok=True)
    return os.path.join(folder, f"{safe_doc_id}.parquet")

def save_chunks(chunks: List[Dict[str, Any]], doc_id: str, base_dir: str = "data/chunks", cfg_hash: str = "default") -> str:
    """Save chunks to Parquet (converts nested dicts/lists to JSON strings for robust schema)."""
    path = get_chunks_parquet_path(doc_id, base_dir, cfg_hash)
    records = []
    for c in chunks:
        row = dict(c)
        row["pages"] = json.dumps(c["pages"])
        row["chunk_conf_stats"] = json.dumps(c["chunk_conf_stats"])
        records.append(row)
    df = pd.DataFrame(records)
    df.to_parquet(path, index=False)
    return path

def load_chunks(doc_id: str, base_dir: str = "data/chunks", cfg_hash: str = "default") -> Optional[List[Dict[str, Any]]]:
    """Load chunks from Parquet if cached."""
    path = get_chunks_parquet_path(doc_id, base_dir, cfg_hash)
    if not os.path.exists(path):
        return None
    df = pd.read_parquet(path)
    records = df.to_dict(orient="records")
    for r in records:
        r["pages"] = json.loads(r["pages"])
        r["chunk_conf_stats"] = json.loads(r["chunk_conf_stats"])
    return records

