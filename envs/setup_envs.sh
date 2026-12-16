#!/usr/bin/env bash
# Recreate the 3 conda envs of the old server under routing/.miniforge (same layout scripts/serve_vlm.sh expects).
#   routing : Tesseract B1 + eval   (from envs/freeze/routing.pip_freeze.txt) + tesseract 5.5.3 binary
#   paddle  : PaddleOCR B1          (from envs/freeze/paddle.pip_freeze.txt)
#   vlm     : vLLM server + B2      (from envs/freeze/vlm.pip_freeze.txt) + tesseract 5.5.3 binary
# Usage: bash envs/setup_envs.sh [routing|paddle|vlm ...]     (default: all three; logs in envs/logs/)
# pip installs with --no-deps: the freeze files are full closures, so we reproduce them exactly instead of
# letting the resolver pick new versions. `pip check` at the end reports anything inconsistent.
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
CONDA="$ROOT/.miniforge/bin/conda"
export PIP_CACHE_DIR="$ROOT/.cache/pip"   # /home is almost full
export PIP_CONFIG_FILE=/dev/null          # /etc/pip.conf adds pypi.ngc.nvidia.com, unreachable from this host
mkdir -p "$ROOT/envs/logs"
python3 "$ROOT/envs/make_requirements.py" >/dev/null

setup_one() {
  local env="$1" index=""
  case "$env" in
    routing|vlm) index="--extra-index-url https://download.pytorch.org/whl/cu124" ;;
    paddle)      index="--extra-index-url https://www.paddlepaddle.org.cn/packages/stable/cu118/"
                 # 1.2 GB wheel, very slow from the Paddle index: fetch it once with envs/fast_download.py
                 # (32 connections, paddle-whl.bj.bcebos.com mirror) into .cache/wheels/, then it is reused here
                 local whl="$ROOT/.cache/wheels/paddlepaddle_gpu-3.2.0-cp311-cp311-linux_x86_64.whl"
                 [ -f "$whl" ] && sed -i "s#^paddlepaddle-gpu==3.2.0\$#$whl#" "$ROOT/envs/paddle.requirements.txt" ;;
  esac
  local prefix="$ROOT/.miniforge/envs/$env"
  echo "=== [$env] pip install $(date)"
  "$prefix/bin/pip" install --no-deps $index -r "$ROOT/envs/$env.requirements.txt" || { echo "FAILED pip install"; return 1; }
  echo "=== [$env] pip check $(date)"
  "$prefix/bin/pip" check || true
  echo "=== [$env] DONE $(date)"
}

create_one() {  # conda envs one at a time: parallel creates race on the shared pkgs cache
  local env="$1" extra_conda=""
  case "$env" in routing|vlm) extra_conda="tesseract=5.5.3" ;; esac
  local prefix="$ROOT/.miniforge/envs/$env"
  echo "=== [$env] conda create $(date)"
  [ -x "$prefix/bin/pip" ] || "$CONDA" create -y -n "$env" -c conda-forge python=3.11.18 pip $extra_conda \
      $(cat "$ROOT/envs/$env.conda_side.txt")
}

envs=("$@"); [ ${#envs[@]} -eq 0 ] && envs=(routing paddle vlm)
for e in "${envs[@]}"; do
  create_one "$e" > "$ROOT/envs/logs/$e.log" 2>&1 || echo "FAILED conda create" >> "$ROOT/envs/logs/$e.log"
done
for e in "${envs[@]}"; do
  grep -q "FAILED" "$ROOT/envs/logs/$e.log" || setup_one "$e" >> "$ROOT/envs/logs/$e.log" 2>&1 &
done
wait
grep -H -E "DONE|FAILED" "$ROOT"/envs/logs/*.log
