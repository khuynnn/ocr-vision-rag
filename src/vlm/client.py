"""One page = one request to an OpenAI-compatible VLM server (vLLM, scripts/serve_vlm.sh).

latency_sec covers only the successful request (perf_counter around the HTTP call); model loading lives in the
server process and retries of failed attempts are not counted.
"""
import base64
import json
import time
import urllib.request
from typing import Any, Dict, Optional

import openai
from openai import OpenAI

RETRYABLE = (openai.APIConnectionError, openai.APITimeoutError, openai.InternalServerError, openai.RateLimitError)


class VLMClient:
    def __init__(self, base_url: str, model: str, prompt: str, gen_params: Dict[str, Any],
                 timeout_sec: float = 600, max_retries: int = 3, retry_backoff_sec: float = 5):
        self.base_url, self.model, self.prompt, self.gen = base_url, model, prompt, dict(gen_params)
        self.max_retries, self.backoff = max_retries, retry_backoff_sec
        # retries are handled here (to count attempts and keep latency of the good attempt only)
        self.client = OpenAI(base_url=base_url, api_key="EMPTY", timeout=timeout_sec, max_retries=0)

    def _messages(self, png_bytes: bytes):
        b64 = base64.b64encode(png_bytes).decode()  # PNG bytes as-is: no re-encode, no resize on the client
        return [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
            {"type": "text", "text": self.prompt}]}]

    def transcribe(self, png_path: str) -> Dict[str, Any]:
        """Returns raw_text, token counts, finish_reason, latency_sec, status ('ok' | 'error'), error, n_attempts."""
        with open(png_path, "rb") as f:
            msgs = self._messages(f.read())
        g = self.gen
        extra = {k: g[k] for k in ("repetition_penalty",) if k in g}  # vLLM-specific sampling params
        err: Optional[str] = None
        for attempt in range(1, self.max_retries + 2):
            try:
                t0 = time.perf_counter()
                r = self.client.chat.completions.create(
                    model=self.model, messages=msgs, temperature=g["temperature"], top_p=g["top_p"],
                    max_tokens=g["max_tokens"], seed=g.get("seed"), extra_body=extra or None)
                latency = time.perf_counter() - t0
                ch = r.choices[0]
                return {"raw_text": ch.message.content or "", "n_input_tokens": r.usage.prompt_tokens,
                        "n_output_tokens": r.usage.completion_tokens, "finish_reason": ch.finish_reason,
                        "latency_sec": round(latency, 4), "status": "ok", "error": None, "n_attempts": attempt,
                        "served_model": r.model}
            except RETRYABLE as e:
                err = f"{type(e).__name__}: {e}"
                if attempt <= self.max_retries:
                    time.sleep(self.backoff * attempt)
            except openai.APIStatusError as e:  # 4xx: request itself is wrong (e.g. context too long) -> no retry
                err = f"{type(e).__name__}: {e}"
                break
        return {"raw_text": None, "n_input_tokens": None, "n_output_tokens": None, "finish_reason": None,
                "latency_sec": None, "status": "error", "error": err[:2000] if err else None, "n_attempts": attempt,
                "served_model": None}

    def server_info(self) -> Dict[str, Any]:
        """Served model ids and vLLM version (for run_meta / reproducibility)."""
        info: Dict[str, Any] = {"base_url": self.base_url}
        try:
            info["models"] = [m.id for m in self.client.models.list().data]
        except Exception as e:  # server down -> caller decides
            info["models_error"] = str(e)
        try:
            root = self.base_url.rsplit("/v1", 1)[0]
            info["vllm_version"] = json.load(urllib.request.urlopen(root + "/version", timeout=10)).get("version")
        except Exception:
            info["vllm_version"] = None
        return info
