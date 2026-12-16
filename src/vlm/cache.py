"""Per-page VLM cache (require_b2: key = model + prompt hash + params + image hash).

Layout: {cache_dir}/{key[:2]}/{key}.json, one file per page, written atomically, so a run stopped mid-document
resumes without re-sending finished pages. Only finished responses are cached (status 'ok', including truncated
ones); request errors are not, so they are retried on the next run. Quality flags are NOT cached: they are
recomputed from raw_text, so changing a threshold never invalidates the cache.
"""
import hashlib
import json
import os
import threading
from typing import Any, Dict, Optional


def sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def cache_key(model: str, prompt_hash: str, gen_params: Dict[str, Any], image_params: Dict[str, Any],
              image_sha256: str) -> str:
    payload = {"model": model, "prompt_hash": prompt_hash, "gen_params": gen_params,
               "image_params": image_params, "image_sha256": image_sha256}
    return sha256_text(json.dumps(payload, sort_keys=True))


class PageCache:
    def __init__(self, cache_dir: str):
        self.dir = cache_dir
        os.makedirs(cache_dir, exist_ok=True)

    def path(self, key: str) -> str:
        return os.path.join(self.dir, key[:2], f"{key}.json")

    def get(self, key: str) -> Optional[Dict[str, Any]]:
        p = self.path(key)
        if not os.path.exists(p):
            return None
        try:
            with open(p, encoding="utf-8") as f:
                return json.load(f)
        except (json.JSONDecodeError, OSError):  # half-written file from a crash: treat as missing
            return None

    def put(self, key: str, record: Dict[str, Any]) -> None:
        p = self.path(key)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        tmp = f"{p}.tmp{os.getpid()}_{threading.get_ident()}"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(record, f, ensure_ascii=False)
        os.replace(tmp, p)
