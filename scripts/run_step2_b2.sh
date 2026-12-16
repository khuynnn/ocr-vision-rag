#!/usr/bin/env bash
# Step 2 (15/12/2026): B2a = VLM-all (Qwen2.5-VL-7B via vLLM) on every B1 eval page of the new dev split.
#   1. start the vLLM server (scripts/serve_vlm.sh) on GPU $GPU, wait until it answers
#   2. pilot: first PILOT pages at concurrency 1 -> clean per-page latency (require_b2 step 5)
#   3. full run at concurrency $CONC (pilot pages come from the page cache) -> runs/b2_dev200_v2
#   4. text metrics: Paddle OCR vs our VLM vs GT (pipelines/eval_b1_text.py --vlm_dir) -> runs/b2_dev200_v2_text
#   5. stop the server (frees the GPU)
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; cd "$ROOT"
GPU="${GPU:-0}"; PORT="${PORT:-8799}"; CONC="${CONC:-4}"; PILOT="${PILOT:-30}"   # PORT must match vlm.base_url in configs/b2_config.yaml
export GPU_UTIL="${GPU_UTIL:-0.95}"   # GPU0 = MIG 4g.40gb: ~0.95*40 - ~15GB others = ~23GB for us (15-12)
export MAX_LEN="${MAX_LEN:-16384}" MAX_PIXELS="${MAX_PIXELS:-4000000}"   # passed to serve_vlm.sh (lower if KV OOM)
export MAX_NUM_SEQS="${MAX_NUM_SEQS:-$CONC}"   # server batch size = client concurrency (8 x ~6.3k tok = ~50k < 80k KV on MIG 40GB)
SKIP_PILOT="${SKIP_PILOT:-0}"   # 1 = keep the existing pilot run (re-running it would hit the cache and overwrite its conc-1 latency)
ENVS="$ROOT/.miniforge/envs"; LOG=runs/logs/step2_b2; mkdir -p "$LOG"
LOW="nice -n 10 ionice -c2 -n7"   # low CPU + disk priority: this host is shared (15/12 load spike)

echo "=== server start $(date)"
if (exec 3<>/dev/tcp/127.0.0.1/$PORT) 2>/dev/null; then
  echo "PORT $PORT ALREADY IN USE: pick another (PORT=... and vlm.base_url in configs/b2_config.yaml)"; exit 1
fi
GPU=$GPU PORT=$PORT setsid $LOW bash scripts/serve_vlm.sh > "$LOG/vllm_server.log" 2>&1 < /dev/null &
SERVER_PID=$!
trap 'kill $SERVER_PID 2>/dev/null; pkill -f "vllm serve" -u "$(id -u)" 2>/dev/null' EXIT
for i in $(seq 1 120); do
  curl -sf "http://127.0.0.1:$PORT/v1/models" >/dev/null && break
  kill -0 $SERVER_PID 2>/dev/null || { echo "SERVER DIED"; tail -30 "$LOG/vllm_server.log"; exit 1; }
  sleep 10
done
curl -sf "http://127.0.0.1:$PORT/v1/models" >/dev/null || { echo "SERVER NOT READY"; exit 1; }
echo "=== server ready $(date)"

if [ "$SKIP_PILOT" = 1 ]; then
  echo "=== pilot skipped (SKIP_PILOT=1) $(date)"
else
  $LOW "$ENVS/vlm/bin/python" pipelines/run_b2_vlm.py --run_id b2_dev200_v2_pilot --max_pages "$PILOT" --concurrency 1 > "$LOG/pilot.log" 2>&1
  echo "=== pilot exit=$? $(date)"
fi
$LOW "$ENVS/vlm/bin/python" pipelines/run_b2_vlm.py --run_id b2_dev200_v2 --concurrency "$CONC" > "$LOG/full.log" 2>&1
echo "=== full exit=$? $(date)"

OUT_DIR=$(grep -o '"out_dir": "[^"]*"' runs/b2_dev200_v2/vlm_run_summary.json | cut -d'"' -f4)
$LOW "$ENVS/paddle/bin/python" pipelines/eval_b1_text.py --run_id b2_dev200_v2_text --vlm_dir "$OUT_DIR" > "$LOG/eval.log" 2>&1
echo "=== eval exit=$? (vlm_dir=$OUT_DIR) $(date)"
echo "=== ALL DONE $(date)"
