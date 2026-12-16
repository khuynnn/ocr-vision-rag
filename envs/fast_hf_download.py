"""Download a HF model repo fast: every LFS file with envs/fast_download.py (N range connections, sha256 checked),
small files directly. Output: a plain folder usable as `vllm serve <folder>`.
Usage: python envs/fast_hf_download.py REPO OUT_DIR [CONN_PER_FILE] [PARALLEL_FILES]"""
import json, os, subprocess, sys, urllib.request
from concurrent.futures import ThreadPoolExecutor

repo, out = sys.argv[1], sys.argv[2]
conn = sys.argv[3] if len(sys.argv) > 3 else "8"
par = int(sys.argv[4]) if len(sys.argv) > 4 else 5
here = os.path.dirname(os.path.abspath(__file__))
os.makedirs(out, exist_ok=True)
tree = json.load(urllib.request.urlopen(f"https://huggingface.co/api/models/{repo}/tree/main", timeout=60))
files = [f for f in tree if f["type"] == "file"]
print(f"{len(files)} files, {sum(f['size'] for f in files)/1e9:.2f} GB", flush=True)


def get(f):
    dst = os.path.join(out, f["path"])
    url = f"https://huggingface.co/{repo}/resolve/main/{f['path']}"
    if os.path.exists(dst) and os.path.getsize(dst) == f["size"]:
        return f"skip {f['path']}"
    if f.get("lfs"):
        r = subprocess.run([sys.executable, os.path.join(here, "fast_download.py"), url, dst, conn, f["lfs"]["oid"]],
                           capture_output=True, text=True)
        return f"{'OK ' if r.returncode == 0 else 'FAIL'} {f['path']} {r.stdout.strip().splitlines()[-1] if r.stdout.strip() else r.stderr[-300:]}"
    urllib.request.urlretrieve(url, dst)
    return f"OK  {f['path']}"


with ThreadPoolExecutor(par) as ex:
    for msg in ex.map(get, files):
        print(msg, flush=True)
bad = [f["path"] for f in files if not (os.path.exists(os.path.join(out, f["path"])) and
                                         os.path.getsize(os.path.join(out, f["path"])) == f["size"])]
print("ALL OK" if not bad else f"MISSING {bad}")
