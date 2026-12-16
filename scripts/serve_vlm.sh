#!/usr/bin/env bash
# B2 (require_b2.md): serve the VLM with vLLM as an OpenAI-compatible server.
# Model load time stays in this process, so per-page latency measured by the client excludes it.
#
#   bash scripts/serve_vlm.sh                 # GPU 0, port 8799
#   GPU=1 PORT=8766 bash scripts/serve_vlm.sh
#
# Env:
#   GPU        physical GPU index (nvidia-smi)                  default 0
#   PORT       server port                                      default 8799 (8000, 8765 are taken on this shared host)
#   MODEL      HF repo id                                       default Qwen/Qwen2.5-VL-7B-Instruct
#   GPU_UTIL   vLLM 0.8.5 (V1) budget = GPU_UTIL * total GPU memory, and memory held by OTHER processes
#              counts against it. So vLLM gets ~ GPU_UTIL*80GB - (used by others). With ~55GB used by
#              others on GPU0: 0.96 -> ~22GB for us (15.6GB weights + activations + ~3GB KV cache).
#              default 0.55 (new server, 15/12/2026: ~20GB used by others on GPU0 -> ~24GB for us);
#              re-check `nvidia-smi` before starting
#              15/12/2026 16:40: GPU0 is now in MIG mode -> CUDA_VISIBLE_DEVICES=0 is the 4g.40gb instance,
#              so "total" is 40GB, not 80GB. ~15GB used by others -> 0.95*40 - 15 = ~23GB for us
#              (15.6GB weights + activations + KV cache). 0.75 left < weights -> "No available memory
#              for the cache blocks". Default now 0.95.
#   MAX_LEN    max context (visual + prompt + output tokens)    default 16384
#   MAX_PIXELS image max pixels for the processor               default 4000000 (> 1700x2200 page at 200 DPI: no downscale)
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"

GPU="${GPU:-0}"
PORT="${PORT:-8799}"
MODEL="${MODEL:-Qwen/Qwen2.5-VL-7B-Instruct}"
# weights: local folder if present (envs/fast_hf_download.py, much faster than the HF client here), else HF hub.
# The API name stays $MODEL either way: it is part of the B2 cache key (configs/b2_config.yaml vlm.model).
MODEL_PATH="${MODEL_PATH:-$ROOT/models/$(basename "$MODEL")}"
[ -f "$MODEL_PATH/config.json" ] || MODEL_PATH="$MODEL"
GPU_UTIL="${GPU_UTIL:-0.95}"   # GPU0 = MIG 4g.40gb: ~0.95*40 - ~15GB others = ~23GB for us (15-12)
MAX_LEN="${MAX_LEN:-16384}"
MAX_PIXELS="${MAX_PIXELS:-4000000}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-4}"   # max requests batched together; KV cache (~80k tokens on MIG 40GB) fits ~12 pages of ~6.3k

export HF_HOME="$ROOT/.cache/huggingface"     # /home is almost full: keep weights on /var
export VLLM_CACHE_ROOT="$ROOT/.cache/vllm"   # torch.compile cache, same reason
export CUDA_DEVICE_ORDER=PCI_BUS_ID   # CUDA's default order != nvidia-smi index on this host
export CUDA_VISIBLE_DEVICES="$GPU"
export VLLM_LOGGING_LEVEL="${VLLM_LOGGING_LEVEL:-INFO}"

exec "$ROOT/.miniforge/envs/vlm/bin/vllm" serve "$MODEL_PATH" \
  --served-model-name "$MODEL" \
  --port "$PORT" \
  --dtype bfloat16 \
  --gpu-memory-utilization "$GPU_UTIL" \
  --max-model-len "$MAX_LEN" \
  --max-num-seqs "$MAX_NUM_SEQS" \
  --limit-mm-per-prompt image=1,video=0 \
  --mm-processor-kwargs "{\"max_pixels\": $MAX_PIXELS}" \
  --seed 42 \
  --disable-log-requests
