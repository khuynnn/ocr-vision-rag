"""Turn the old runs' pip_freeze.txt into installable requirement files.

- `pkg @ file:///home/conda/feedstock_root/...` (conda builds): the version is not in the line, so we read it
  from the conda package name when possible (numpy-2.4.6-...whl), else leave it unpinned and let conda decide
  (these packages are installed by conda first, see setup_envs.sh).
- `paddlepaddle-gpu @ file:///var/account/huyen.tts/...whl` -> paddlepaddle-gpu==3.2.0 (from the Paddle cu118 index).
- `-e git+...PaddleOCR@<commit>` -> `-e third_party/PaddleOCR` (same commit is checked out there).
"""
import re, sys, os

R = "/var/account/huyennk/routing"
SRC = {  # copied from the old runs (b1_dev_200_v2, b1_paddle_dev200, b2_test_rerun) before they were removed, 16/12
    "routing": f"{R}/envs/freeze/routing.pip_freeze.txt",   # Tesseract B1 + eval
    "paddle": f"{R}/envs/freeze/paddle.pip_freeze.txt",     # PaddleOCR B1
    "vlm": f"{R}/envs/freeze/vlm.pip_freeze.txt",           # vLLM server + B2 client
}
out_dir = f"{R}/envs"
os.makedirs(out_dir, exist_ok=True)
for env, path in SRC.items():
    pinned, conda_side = [], []
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("-e ") and "PaddleOCR" in line:
            pinned.append(f"-e {R}/third_party/PaddleOCR")
            continue
        m = re.match(r"^([A-Za-z0-9_.\-]+) @ (.+)$", line)
        if m:
            name, url = m.groups()
            if name == "paddlepaddle-gpu":
                pinned.append("paddlepaddle-gpu==3.2.0")
                continue
            v = re.search(rf"{name.replace('-', '[-_]')}-(\d[\w.]*?)-cp", url, re.I)
            if v:
                pinned.append(f"{name}=={v.group(1)}")
            else:
                conda_side.append(name)  # installed by conda, keep whatever version it gives
            continue
        pinned.append(line)
    open(f"{out_dir}/{env}.requirements.txt", "w").write("\n".join(pinned) + "\n")
    open(f"{out_dir}/{env}.conda_side.txt", "w").write("\n".join(conda_side) + "\n")
    print(env, len(pinned), "pinned;", len(conda_side), "conda-side:", " ".join(conda_side))
