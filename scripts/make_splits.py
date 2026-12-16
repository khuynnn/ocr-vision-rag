"""Doc-level Dev/Test split of the English OHR-Bench QAs.

Rule (README 3.3): no document appears in more than one split, so nothing leaks between dev and test.
Per domain:
  1. Shuffle the domain's docs (fixed seed).
  2. Hand docs to dev/test one at a time, always to the split furthest from its target. A doc gives at most
     `cap` QAs, so one big doc cannot fill a split by itself. `cap` is the smallest value (per domain) for
     which both splits can still be filled, so QAs spread over as many docs as possible. Stop once every split
     has CAPACITY_MARGIN x its target. Docs left over go to the "unused" pool (kept for router training later).
  3. Inside each split, sample QAs round-robin over its docs (one QA per doc per round, at most `cap` per doc).
     Docs that end up with no sampled QA are moved back to "unused".
Domain targets are proportional to the domain's share of all English QAs (largest-remainder rounding).

Outputs (data/splits/): dev_{N}.json/.parquet, test_{N}.json/.parquet, split_manifest.json
Usage: python scripts/make_splits.py [--dev 200] [--test 1000] [--seed 42]
"""
import argparse, collections, hashlib, json, math, os, random

import pandas as pd

CAPACITY_MARGIN = 1.3
PDF_DIRS = ["data/en_data/pdfs", "data/ohrbench"]  # same roots as src/rendering/renderer.py (minus the slow walk)


def has_pdf(doc_name):
    fn = os.path.basename(doc_name) + ".pdf"
    return any(os.path.exists(os.path.join(r, d, fn)) for r in PDF_DIRS for d in os.listdir(r)
               if os.path.isdir(os.path.join(r, d)))


def assign(docs, sizes, need, cap):
    """Greedy doc -> split assignment with per-doc cap. Returns (pools, next_index, feasible)."""
    have = {s: 0 for s in need}
    pools = {s: [] for s in need}
    i = 0
    while i < len(docs) and any(have[s] < CAPACITY_MARGIN * need[s] for s in need):
        s = max(need, key=lambda s: (CAPACITY_MARGIN * need[s] - have[s]) / max(need[s], 1))
        pools[s].append(docs[i])
        have[s] += min(sizes[docs[i]], cap)
        i += 1
    return pools, i, all(have[s] >= need[s] for s in need)


def alloc(total, weights):
    """Largest-remainder apportionment of `total` over `weights` (dict)."""
    s = sum(weights.values())
    raw = {k: total * w / s for k, w in weights.items()}
    out = {k: int(math.floor(v)) for k, v in raw.items()}
    for k in sorted(raw, key=lambda k: raw[k] - out[k], reverse=True)[: total - sum(out.values())]:
        out[k] += 1
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--qas", default="data/en_data/qas_en.json")
    p.add_argument("--out_dir", default="data/splits")
    p.add_argument("--dev", type=int, default=200)
    p.add_argument("--test", type=int, default=1000)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    qas = json.load(open(args.qas, encoding="utf-8"))
    no_pdf = sorted({q["doc_name"] for q in qas if not has_pdf(q["doc_name"])})
    if no_pdf:
        print(f"excluded {len(no_pdf)} doc(s) with no PDF:", no_pdf)
    excluded_qas = sum(q["doc_name"] in no_pdf for q in qas)
    qas = [q for q in qas if q["doc_name"] not in no_pdf]
    rng = random.Random(args.seed)
    by_dom_doc = collections.defaultdict(lambda: collections.defaultdict(list))
    for q in qas:
        by_dom_doc[q["domain"]][q["doc_name"]].append(q)

    dom_counts = {d: sum(len(v) for v in docs.values()) for d, docs in by_dom_doc.items()}
    targets = {"dev": alloc(args.dev, dom_counts), "test": alloc(args.test, dom_counts)}
    splits = {"dev": [], "test": []}
    manifest_docs = {"dev": [], "test": [], "unused": []}

    domain_cap = {}
    for dom in sorted(by_dom_doc):
        docs = sorted(by_dom_doc[dom])
        rng.shuffle(docs)
        sizes = {d: len(by_dom_doc[dom][d]) for d in docs}
        need = {s: targets[s][dom] for s in splits}
        for cap in range(1, max(sizes.values()) + 1):
            pools, i, ok = assign(docs, sizes, need, cap)
            if ok:
                break
        else:
            raise SystemExit(f"[{dom}] not enough QAs for targets {need}")
        domain_cap[dom] = cap
        manifest_docs["unused"] += docs[i:]
        for s in splits:
            per_doc = {d: rng.sample(by_dom_doc[dom][d], min(sizes[d], cap)) for d in pools[s]}
            picked = []
            while len(picked) < need[s] and any(per_doc.values()):
                for d in pools[s]:
                    if per_doc[d] and len(picked) < need[s]:
                        picked.append(per_doc[d].pop())
            if len(picked) < need[s]:
                raise SystemExit(f"[{dom}/{s}] only {len(picked)} QAs, need {need[s]}")
            used = {q["doc_name"] for q in picked}
            manifest_docs[s] += [d for d in pools[s] if d in used]
            manifest_docs["unused"] += [d for d in pools[s] if d not in used]
            splits[s] += picked

    # sanity: doc-disjoint, no duplicate QA, exact sizes
    dsets = {s: {q["doc_name"] for q in splits[s]} for s in splits}
    assert not (dsets["dev"] & dsets["test"]), "doc leak between dev and test"
    assert len({q["qa_id"] for q in splits["dev"] + splits["test"]}) == args.dev + args.test

    os.makedirs(args.out_dir, exist_ok=True)
    summary = {}
    for s, n in (("dev", args.dev), ("test", args.test)):
        rows = sorted(splits[s], key=lambda q: (q["domain"], q["doc_name"], q["qa_id"]))
        base = os.path.join(args.out_dir, f"{s}_{n}")
        with open(base + ".json", "w", encoding="utf-8") as f:
            json.dump(rows, f, ensure_ascii=False, indent=1)
        pd.DataFrame(rows).to_parquet(base + ".parquet", index=False)
        summary[s] = {
            "file": base + ".json",
            "sha256": hashlib.sha256(open(base + ".json", "rb").read()).hexdigest(),
            "n_qas": len(rows),
            "n_docs": len(dsets[s]),
            "max_qas_per_doc": max(collections.Counter(q["doc_name"] for q in rows).values()),
            "by_domain": dict(sorted(collections.Counter(q["domain"] for q in rows).items())),
            "by_evidence_source": dict(collections.Counter(q["evidence_source"] for q in rows).most_common()),
            "by_answer_form": dict(collections.Counter(q["answer_form"] for q in rows).most_common()),
        }
    manifest = {
        "method": "doc-level, domain-stratified, round-robin QA sampling inside each split",
        "seed": args.seed, "per_doc_cap_by_domain": domain_cap, "capacity_margin": CAPACITY_MARGIN,
        "source": args.qas, "n_source_qas": len(qas) + excluded_qas,
        "excluded_no_pdf": {"docs": no_pdf, "n_qas": excluded_qas},
        "splits": summary,
        "docs": {k: sorted(v) for k, v in manifest_docs.items()},
        "unused_n_docs": len(manifest_docs["unused"]),
        "unused_n_qas": sum(1 for q in qas if q["doc_name"] in set(manifest_docs["unused"])),
    }
    with open(os.path.join(args.out_dir, "split_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=1)
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "sha256"} for k, v in summary.items()}, indent=1))
    print("unused pool:", manifest["unused_n_docs"], "docs,", manifest["unused_n_qas"], "QAs")


if __name__ == "__main__":
    main()
