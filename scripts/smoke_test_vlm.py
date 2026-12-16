"""B2 step 1 smoke test: send one page image from data/pages to the vLLM server, print usage / finish_reason / latency.

  .miniforge/envs/vlm/bin/python scripts/smoke_test_vlm.py
  .miniforge/envs/vlm/bin/python scripts/smoke_test_vlm.py --image "data/pages/finance_AMAZON_2019_10K/3.png"
"""
import argparse
import base64
import time

from openai import OpenAI

PROMPT = ("Transcribe all text on this page exactly as written, in natural reading order. "
          "Do not summarize, translate, describe images, or add any commentary.")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base_url", default="http://127.0.0.1:8765/v1")
    p.add_argument("--model", default="Qwen/Qwen2.5-VL-7B-Instruct")
    p.add_argument("--image", default="data/pages/finance_AMAZON_2019_10K/0.png")
    p.add_argument("--max_tokens", type=int, default=4096)
    a = p.parse_args()

    client = OpenAI(base_url=a.base_url, api_key="EMPTY")
    print("models:", [m.id for m in client.models.list().data])
    b64 = base64.b64encode(open(a.image, "rb").read()).decode()
    msgs = [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
        {"type": "text", "text": PROMPT}]}]
    for i in range(2):  # 1st = warm-up, 2nd = steady-state latency; also checks determinism at temperature 0
        t = time.perf_counter()
        r = client.chat.completions.create(model=a.model, messages=msgs, temperature=0, max_tokens=a.max_tokens, seed=42)
        dt = time.perf_counter() - t
        out = r.choices[0].message.content
        print(f"[run {i}] latency={dt:.2f}s in_tokens={r.usage.prompt_tokens} out_tokens={r.usage.completion_tokens} "
              f"finish={r.choices[0].finish_reason}")
        if i == 0:
            first = out
    print("deterministic:", first == out)
    print("---- output (first 800 chars) ----\n" + out[:800])


if __name__ == "__main__":
    main()
