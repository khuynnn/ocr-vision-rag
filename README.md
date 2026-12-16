# OCR-Vision-RAG: Confidence- and Retrieval-Aware Selective Routing

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Dataset](https://img.shields.io/badge/Benchmark-OHR--Bench-orange.svg)](#early-results)
[![Status](https://img.shields.io/badge/Status-Active%20Research-brightgreen.svg)](#roadmap)

**Selective OCR-to-VLM routing for Document RAG** — achieve (or surpass) full-VLM accuracy at a fraction of the compute cost by invoking Vision-Language Models *only* when OCR errors actually affect retrieved evidence.

---

## Why This Project?

| Approach | Pros | Cons |
| :--- | :--- | :--- |
| **OCR-only RAG** (PaddleOCR / Tesseract) | Fast & cheap (**~2.8s/page**) | OCR errors in numbers, tables, or scans degrade retrieval & QA |
| **VLM-all RAG** (Qwen2.5-VL-7B) | High visual accuracy on complex layouts | **~9.6× slower** (**~26.7s/page**) and GPU-expensive |
| **Selective Routing (Ours)** | **Near/above VLM-all accuracy** at **~4–15% VLM calls** | Routes only high-risk evidence regions/pages to VLM |

**Core insight — Query-Conditioned OCR Risk:** An OCR error only matters if it lies inside the *evidence span* used to answer the query (`risk = evidence_contribution × (1 − ocr_confidence)`), combined with layout and cross-engine signals.

---

## Architecture

```text
Offline Ingestion (once per document)
  PDF ──▶ Render Pages ──▶ Fast OCR (word-level conf + bbox) ──▶ Chunk & Index

Online Query-Time Routing
  Query ──▶ Retrieve Top-k Chunks
              ├── Tier 1: OCR confidence & text anomaly       (cheap, all top-k)
              ├── Tier 2: Masked-LM / 2-engine disagreement   (suspect chunks)
              └── Tier 3: Evidence-span × OCR confidence      (gray-zone chunks)
                      │
                      ▼
               [ Selective Router ]
                 ├── ACCEPT       ──▶ Use OCR text directly
                 ├── REOCR_REGION ──▶ Re-OCR cropped bbox with VLM
                 └── VLM_PAGE     ──▶ Full-page VLM transcription (cached back)
```

---

## Early Results (Phase 1 — OHR-Bench `dev_200`)

Evaluated on **200 queries across 67 documents (817 pages)** from OHR-Bench (document-level split, zero doc leakage) using BM25 retrieval, PaddleOCR (GPU), and Qwen2.5-VL-7B-Instruct (vLLM):

| Pipeline | Evidence Recall@5 | Evidence MRR@5 | Page Recall@5 | VLM Pages Used | Median Latency / Page |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **B1: OCR-only** (PaddleOCR) | 85.5% | 0.782 | **97.0%** | 0% (0 / 817) | **2.78 s** |
| **B2: VLM-all** (Qwen2.5-VL-7B) | 90.0% | 0.818 | 95.0% | 100% (817 / 817) | 26.69 s (~9.6×) |
| **B2 + OCR Fallback** | 91.0% | 0.830 | 95.5% | 100% (fallback 33) | 26.69 s |
| **Oracle Selective Routing** (upper bound) | **91.5%** | **0.842** | **97.0%** | **3.9% (32 / 817)** | ~OCR speed |

> **Key takeaway:** On `dev_200`, VLM is **~9.6× slower** than PaddleOCR, yet selectively routing just **3.9% of pages** to the VLM already surpasses VLM-all in Evidence Recall@5 (**91.5% vs. 90.0%**) and MRR@5 (**0.842 vs. 0.818**).

---

## Quick Start

### 1. Environment Setup
The project uses isolated Conda environments for routing/retrieval (`routing`), OCR (`paddle`), and VLM serving (`vlm`):

```bash
bash envs/setup_envs.sh
python envs/smoke_test.py
```

### 2. Download Model & Prepare Data
Download `Qwen2.5-VL-7B-Instruct` locally (optional; `serve_vlm.sh` falls back to HuggingFace Hub):

```bash
python envs/fast_hf_download.py Qwen/Qwen2.5-VL-7B-Instruct models/Qwen2.5-VL-7B-Instruct
```

Place OHR-Bench under `data/ohrbench/` and build document-level splits:

```bash
python scripts/make_splits.py
```

### 3. Run Baselines
```bash
# Step 1: B1 OCR-only (PaddleOCR on GPU + Tesseract on CPU) & text evaluation
GPU=0 bash scripts/run_step1_b1.sh

# Step 2: B2 VLM-all (serves Qwen2.5-VL-7B via vLLM, runs pilot + full split)
GPU=0 PORT=8799 bash scripts/run_step2_b2.sh

# Step 3: Retrieval & oracle routing evaluation
python pipelines/run_b2_retrieval.py
```

---

## Repository Structure

```text
├── configs/       # YAML configs for B1 (OCR) and B2 (VLM) pipelines
├── docs/          # Detailed research plan, phase reports, and baseline specs
├── envs/          # Conda/pip requirements, frozen locks, and setup scripts
├── pipelines/     # End-to-end experiment runners (OCR, VLM, eval, retrieval, latency)
├── prompts/       # VLM transcription prompts
├── scripts/       # Shell entrypoints, vLLM server launcher, and sanity checks
└── src/
    ├── rendering/ # PDF-to-image page renderer
    ├── ocr/       # PaddleOCR & Tesseract runners + reading-order sorting
    ├── vlm/       # vLLM OpenAI-compatible client, caching, and quality checks
    ├── chunking/  # Token-level chunking with OCR token/bbox mapping
    ├── retrieval/ # BM25 search
    ├── storage/   # Metadata store
    └── evaluation/# Text (CER/WER/NED) & retrieval evaluators
```

---

## Roadmap

- [x] **Phase 0:** Literature review & research formulation ([phase0_report.md](docs/phase0_report.md))
- [x] **Phase 1:** B1 (OCR-only) & B2 (VLM-all) baselines, latency benchmark, and Oracle routing upper bound
- [ ] **Phase 2:** Token-level OCR confidence calibration (ECE / AUROC) & layout metadata store
- [ ] **Phase 3–5:** 3-tier error detector (Tier 1 anomaly, Tier 2 MLM/2-engine, Tier 3 evidence × confidence)
- [ ] **Phase 6:** Learned cost-aware router (Logistic Regression / LightGBM) & Pareto cost–accuracy evaluation

---

## Documentation

For the full research design, hypotheses, ablation plan, and baseline specifications, see:
- [Full Research Plan](docs/README.md)
- [Phase 0 Literature Report](docs/phase0_report.md)
- [Phase 1 Plan](docs/phase1_plan.md)
- [B1 & B2 Specifications](docs/require_b1.md) / [B2 Details](docs/require_b2.md)
