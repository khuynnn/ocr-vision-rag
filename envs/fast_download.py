"""Parallel HTTP range download (N connections) -> one file, then sha256 check.
Usage: python fast_download.py URL[,URL2,...] OUT [N] [SHA256]
Several mirror URLs (comma-separated) are used round-robin per part, so their bandwidth adds up.
Uses only N sockets + small buffers: light on CPU/RAM, the gain comes from many TCP streams to a slow CDN."""
import sys, os, hashlib, threading, time, urllib.request

urls, out = sys.argv[1].split(","), sys.argv[2]
url = urls[0]
n = int(sys.argv[3]) if len(sys.argv) > 3 else 16
want = sys.argv[4] if len(sys.argv) > 4 else None

req = urllib.request.Request(url, method="HEAD")
with urllib.request.urlopen(req, timeout=30) as r:
    size = int(r.headers["Content-Length"])
    assert r.headers.get("Accept-Ranges", "") == "bytes", "server does not support ranges"
print(f"size {size/1e6:.1f} MB, {n} parts", flush=True)

part = (size + n - 1) // n
done = [0] * n
errors = []


def worker(i):
    start, end = i * part, min(size, (i + 1) * part) - 1
    path = f"{out}.part{i}"
    for attempt in range(20):  # resume the same part on network errors
        have = os.path.getsize(path) if os.path.exists(path) else 0
        if start + have > end:
            done[i] = have
            return
        try:
            rq = urllib.request.Request(urls[(i + attempt) % len(urls)], headers={"Range": f"bytes={start + have}-{end}"})
            with urllib.request.urlopen(rq, timeout=60) as r, open(path, "ab") as f:
                while True:
                    b = r.read(1 << 20)
                    if not b:
                        break
                    f.write(b)
                    have += len(b)
                    done[i] = have
            if start + have > end:
                return
        except Exception as e:
            time.sleep(min(30, 2 ** attempt))
    errors.append(i)


ts = [threading.Thread(target=worker, args=(i,), daemon=True) for i in range(n)]
t0 = time.time()
for t in ts:
    t.start()
while any(t.is_alive() for t in ts):
    time.sleep(15)
    got = sum(done)
    el = time.time() - t0
    print(f"{got/1e6:7.1f}/{size/1e6:.1f} MB  {got/1e6/el:5.2f} MB/s  eta {((size-got)/max(got/el,1))/60:4.1f} min", flush=True)
if errors:
    sys.exit(f"parts failed: {errors}")

h = hashlib.sha256()
with open(out, "wb") as f:
    for i in range(n):
        with open(f"{out}.part{i}", "rb") as p:
            while True:
                b = p.read(1 << 22)
                if not b:
                    break
                f.write(b)
                h.update(b)
        os.remove(f"{out}.part{i}")
assert os.path.getsize(out) == size
print("sha256", h.hexdigest())
if want and h.hexdigest() != want:
    sys.exit("SHA256 MISMATCH")
print("DONE")
