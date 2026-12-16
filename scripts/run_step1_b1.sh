#!/usr/bin/env bash
# Step 1 (15/12/2026): re-run B1 on the new doc-level dev split (data/splits/dev_200.json).
#   - PaddleOCR (main engine): the 67 docs are split into N_SHARDS sub-splits, OCR'd in parallel on one GPU
#     (each process ~2-4 GB VRAM), filling the per-doc OCR cache. Then one normal run over the full split
#     reads the cache and writes the official metrics (runs/b1_paddle_dev200_v2).
#   - Tesseract (comparison engine): runs on CPU at the same time (runs/b1_tess_dev200_v2).
#   - Then pipelines/eval_b1_text.py for CER/WER vs GT and vs the Qwen2.5-VL reference (paddle env: jiwer).
# Load limits: CPU jobs under `nice`, Tesseract 24 workers (64 cores), GPU picked by the caller.
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; cd "$ROOT"
GPU="${GPU:-0}"; N_SHARDS="${N_SHARDS:-3}"; TESS_WORKERS="${TESS_WORKERS:-24}"
ENVS="$ROOT/.miniforge/envs"
SPLIT=data/splits/dev_200.json
LOG=runs/logs/step1_b1_dev200_v2; mkdir -p "$LOG" data/splits/shards
export PADDLE_PDX_CACHE_HOME="$ROOT/.cache/paddlex"   # model weights on /var, /home is almost full
export CUDA_DEVICE_ORDER=PCI_BUS_ID                   # CUDA's default order != nvidia-smi index on this host
export CUDA_VISIBLE_DEVICES="$GPU"                    # config device gpu:0 = this GPU (nvidia-smi index)

# configs: same as configs/b1_config.yaml, only the engine / worker count differ
"$ENVS/routing/bin/python" - <<EOF
import yaml
c = yaml.safe_load(open("configs/b1_config.yaml"))
c["ocr"]["engine"] = "tesseract"; c["ocr"]["tesseract"]["max_workers"] = $TESS_WORKERS
yaml.safe_dump(c, open("$LOG/b1_config_tesseract.yaml", "w"), sort_keys=False)
import json
qas = json.load(open("$SPLIT")); docs = sorted({q["doc_name"] for q in qas})
for k in range($N_SHARDS):
    mine = set(docs[k::$N_SHARDS])
    json.dump([q for q in qas if q["doc_name"] in mine], open(f"data/splits/shards/dev_200_shard{k}.json", "w"))
print("docs", len(docs), "shards", $N_SHARDS)
EOF

echo "=== start $(date)"
# Tesseract on CPU (background)
( nice -n 10 "$ENVS/routing/bin/python" pipelines/run_b1_ocr.py --config "$LOG/b1_config_tesseract.yaml" \
    --split $SPLIT --run_id b1_tess_dev200_v2 > "$LOG/tesseract.log" 2>&1; echo "tesseract exit=$?" >> "$LOG/tesseract.log" ) &
TESS_PID=$!

# Paddle shards on the GPU
pids=()
for k in $(seq 0 $((N_SHARDS - 1))); do
  nice -n 5 "$ENVS/paddle/bin/python" pipelines/run_b1_ocr.py --split data/splits/shards/dev_200_shard$k.json \
      --run_id _shards/b1_paddle_dev200_v2_shard$k > "$LOG/paddle_shard$k.log" 2>&1 &
  pids+=($!)
done
fail=0; for p in "${pids[@]}"; do wait $p || fail=1; done
echo "=== paddle shards done (fail=$fail) $(date)"
[ $fail -eq 0 ] || { echo "PADDLE SHARD FAILED, see $LOG/paddle_shard*.log"; }

# official Paddle run over the full split (reads the OCR cache)
"$ENVS/paddle/bin/python" pipelines/run_b1_ocr.py --split $SPLIT --run_id b1_paddle_dev200_v2 > "$LOG/paddle_full.log" 2>&1
echo "=== paddle full run exit=$? $(date)"
# keep the real per-doc OCR time from the shards next to the official run
cat runs/_shards/b1_paddle_dev200_v2_shard*/ingest_docs.jsonl > runs/b1_paddle_dev200_v2/ingest_docs_ocr_shards.jsonl
"$ENVS/paddle/bin/python" pipelines/eval_b1_text.py --split $SPLIT --run_id b1_paddle_dev200_v2 > "$LOG/eval_paddle.log" 2>&1
echo "=== eval paddle exit=$? $(date)"

wait $TESS_PID
echo "=== tesseract done $(date)"
TESS_OCR_DIR=$(grep -o "ocr_hash=[0-9a-f]*" "$LOG/tesseract.log" | head -1 | cut -d= -f2)
"$ENVS/paddle/bin/python" pipelines/eval_b1_text.py --split $SPLIT --run_id b1_tess_dev200_v2 \
    --ocr_dir "data/ocr/tesseract_$TESS_OCR_DIR" > "$LOG/eval_tesseract.log" 2>&1
echo "=== eval tesseract exit=$? $(date)"
echo "=== ALL DONE $(date)"
