"""Sanity checks (require_b1 section 7):
1) draw bboxes of a random chunk's tokens on the page image -> verify chunk->token->bbox mapping
2) reverse check: chunk text == join(tokens[token_start:token_end])
3) confidence histogram, assert conf in [0,1] and no -1
Outputs to runs/sanity_b1/."""
import os, sys, glob, json, random, yaml
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
sys.path.insert(0, ".")
from src.storage.metadata_store import compute_config_hash, load_chunks
from src.chunking.token_chunker import verify_chunk_mapping
from pipelines.run_b1_ocr import make_ocr_engine

cfg = yaml.safe_load(open("configs/b1_config.yaml"))
c = cfg["chunking"]
engine, _, ocr_key, _ = make_ocr_engine(cfg)
ocr_hash = compute_config_hash(ocr_key)
chunk_hash = compute_config_hash({"unit": c["unit"], "chunk_size": c["chunk_size"], "overlap": c["overlap"],
                                  "cross_page": c["cross_page"], "low_conf_threshold": c["low_conf_threshold"],
                                  "ocr_hash": ocr_hash})
out = f"runs/sanity_b1_{engine}"; os.makedirs(out, exist_ok=True)
random.seed(cfg["project"]["seed"])

files = [f for f in glob.glob(f"data/ocr/{engine}_{ocr_hash}/*.parquet")]
dfs = {f: pd.read_parquet(f) for f in files}
dfs = {f: d for f, d in dfs.items() if not d.empty}

# 2) reverse mapping on ALL chunks
n_ok = n_all = 0
for f, df in dfs.items():
    doc_id = df["doc_id"].iloc[0]
    toks = df.to_dict("records")
    for ch in load_chunks(doc_id, cfg["storage"]["chunks_dir"], chunk_hash) or []:
        n_all += 1; n_ok += verify_chunk_mapping(ch, toks)
print(f"[mapping] chunk text == tokens[token_start:token_end]: {n_ok}/{n_all}")

# 1) draw 6 random chunks
for f in random.sample(list(dfs), 6):
    df = dfs[f]; doc_id = df["doc_id"].iloc[0]
    ch = random.choice(load_chunks(doc_id, cfg["storage"]["chunks_dir"], chunk_hash))
    toks = df[(df.token_idx >= ch["token_start"]) & (df.token_idx < ch["token_end"])]
    page = int(toks.page_idx.iloc[0])
    img = Image.open(os.path.join(cfg["storage"]["pages_dir"], doc_id.replace("/", "_"), f"{page}.png")).convert("RGB")
    d = ImageDraw.Draw(img)
    for _, t in toks.iterrows():
        x0, y0, x1, y1 = t.bbox
        col = (220, 30, 30) if t.conf < c["low_conf_threshold"] else (30, 160, 60)
        d.rectangle([x0, y0, x1, y1], outline=col, width=2)
    name = f"{out}/bbox_{doc_id.replace('/', '_')[:60]}_p{page}.png"
    img.save(name)
    print(f"[bbox] {name} | {len(toks)} tokens | red = conf < {c['low_conf_threshold']}")

# 3) confidence histogram
conf = np.concatenate([d.conf.values for d in dfs.values()])
assert conf.min() >= 0 and conf.max() <= 1, "conf out of [0,1]"
hist, edges = np.histogram(conf, bins=20, range=(0, 1))
pct = {p: round(float(np.percentile(conf, p)), 3) for p in [1, 5, 10, 25, 50]}
print(f"[conf] n={len(conf)} min={conf.min():.3f} max={conf.max():.3f} percentiles={pct}")
print(f"[conf] share below threshold {c['low_conf_threshold']}: {(conf < c['low_conf_threshold']).mean():.3f}")
try:
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    plt.figure(figsize=(7, 3.5)); plt.hist(conf, bins=50); plt.yscale("log")
    plt.axvline(c["low_conf_threshold"], color="r", ls="--", label="low_conf_threshold")
    plt.xlabel(f"{engine} word conf"); plt.ylabel("count (log)"); plt.legend(); plt.tight_layout()
    plt.savefig(f"{out}/conf_hist.png", dpi=120)
except ImportError:
    pass
json.dump({"mapping_ok": n_ok, "mapping_total": n_all, "conf_percentiles": pct,
           "hist_counts": hist.tolist(), "hist_edges": edges.round(2).tolist()},
          open(f"{out}/sanity.json", "w"), indent=2)
