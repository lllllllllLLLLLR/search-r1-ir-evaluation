# Search-R1: Independent Reproduction, Zero-Shot BEIR Evaluation & Local 6-System IR Demo

[![Paper](https://img.shields.io/badge/Paper-COLM%202025%20(arXiv:2503.09516)-3d5a6c)](https://arxiv.org/abs/2503.09516)
[![Benchmark](https://img.shields.io/badge/BEIR%20Eval-2%2C029%20Queries-496e55)](#2-zero-shot-transfer-to-beir-ad-hoc-ranking-2029-queries)
[![Reproduction](https://img.shields.io/badge/HotpotQA-300q%204--Arm%20Ablation-3d5a6c)](#1-hotpotqa-300-question-controlled-ablation-multi-hop-qa)
[![Slides](https://img.shields.io/badge/Slides-15--Slide%20Deck%20(HTML%20%2F%20PDF)-7d6f63)](pairs/23-search-r1/slides.pdf)

> **Empirical study & engineering evaluation of [Search-R1](https://arxiv.org/abs/2503.09516)** (*Training LLMs to Reason and Leverage Search Engines with Reinforcement Learning*, Jin et al., COLM 2025), conducted for the **M2 Information Retrieval 2 Seminar** at **Université Paris-Saclay**.

This repository contains a complete, reproducible evaluation pipeline, controlled multi-hop QA ablation, zero-shot BEIR ranking adaptation over a frozen BM25 index, behavioral error analysis, a local 6-system interactive web demo, and a 15-slide academic presentation deck.

---

## Executive Summary & Key Findings

**Central question:** *Does Search-R1’s RL-learned search policy improve QA through stronger answer synthesis, single-shot query expansion, or genuine multi-hop evidence discovery—and does it transfer zero-shot to standard ad-hoc Information Retrieval (BEIR)?*

1. **Pre-Test Protocol Diagnosis (Zero Qrels Leakage):** On 15 unlabeled queries, the official released `qwen2.5-3b-em-ppo-v0.2` base checkpoint collapsed into verbatim query copying (**5/15** and **8/15** valid searches). Switching to the official Instruct checkpoint (`PeterJinGo/SearchR1-nq_hotpotqa_train-qwen2.5-3b-it-em-ppo`, rev `67abf21762`, chat template on, greedy `T = 0.0`) unlocked **15/15 (100%)** valid multi-turn search.
2. **HotpotQA Smoking-Gun Finding (300q, 4 Controlled Arms):**
   - **Not better synthesis:** Conditioned on retrieving both gold passages, EM is **identical** between Single-turn RAG (**58.1%**, `n=124`) and Search-R1 (**58.2%**, `n=196`).
   - **Not 1-shot query expansion:** Capping Search-R1 at 1 search **drops EM by −14.0 pp** vs. verbatim RAG (`0.233` vs `0.373`, `p < 0.001`) because Turn 1 decomposes toward hop 1 alone.
   - **Pure multi-hop evidence discovery:** Unlocking up to 4 searches lifts EM to **0.450** (**`+0.077`** over RAG, 95% CI `[+0.033, +0.123]`, **`p = 0.0011`**) by triggering `≥ 2` searches on **74%** of questions, discovering a new gold passage on Turn 2+ for **123/300** questions, and raising **Both-Gold@3 from 41.3% → 65.3%**.
3. **Zero-Shot Transfer to Ad-Hoc IR (2,029 BEIR Queries):**
   - **SciFact (300q)** & **NFCorpus (323q):** Statistically flat nDCG@10 vs. BM25 (`+0.001`, `p = 0.586`; `+0.002`, `p = 0.473`) with modest **Recall@100** lifts (`+0.010`, `+0.008`), still trailing single-shot `bge-small-en-v1.5`.
   - **ArguAna (1,406q):** Highly significant collapse of **`−0.075` nDCG@10** (`95% CI [−0.091, −0.060]`, **`p = 5.36 × 10⁻²⁰`**) caused by compressing long argumentative paragraphs into short Wikipedia-style factoid lookups.
4. **Reward Alignment Takeaway:** *Search-R1 proves search can be learned as an RL policy, but reward alignment decides where it transfers: Exact-Match rewards win multi-hop QA, whereas ad-hoc IR ranking still needs ranking-aware and cost-aware rewards.*

---

## Method: Bridging a Multi-Turn QA Policy to Ad-Hoc IR Ranking

Search-R1 interleaves reasoning and retrieval over a **frozen** search engine using four XML delimiters (`<think>`, `<search>`, `<information>`, `<answer>`) with an action budget `B = 4` and `top-3` passages per call.

```text
Question ──► [<think> reason ──► <search> sub-query ──► Frozen BM25 (top-3) ──► <information>] × (1..4) ──► <answer>
                                       │
                                       ▼ (collect unique valid sub-queries + original query)
                       Multi-Query Reciprocal Rank Fusion (RRF, k = 60) over Frozen BM25
                                       │
                                       ▼
                           Full Top-100 Ranking (0 valid searches ──► exact BM25 fallback)
```

- **Zero qrels leakage:** No hyperparameter tuning or training is performed on test queries or relevance labels.
- **Graceful degradation:** Queries emitting zero valid searches fall back identically to the base BM25 ranking.

---

## Experimental Results

### 1. HotpotQA 300-Question Controlled Ablation (Multi-Hop QA)

Evaluated on `hotpot_qa/distractor` (`n = 300`, `seed = 42`, pooled BM25 index, locked `Qwen2.5-3B-Instruct PPO` checkpoint, greedy `T = 0.0`). See [pairs/23-search-r1/reproduce.ipynb](pairs/23-search-r1/reproduce.ipynb) and [pairs/23-search-r1/reproduce_summary.json](pairs/23-search-r1/reproduce_summary.json).

| Controlled Arm | EM | Token F1 | Δ EM vs. RAG [95% CI] | p-value | Avg Searches | Gold Rec@3 | Both-Gold@3 | Latency |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| Direct LLM (0 searches) | 0.177 | 0.228 | **−0.197 [−0.250, −0.147]** | < 0.001 | 0.00 | 0.0% | 0.0% | 1.89 s |
| Single-turn RAG (BM25 top-3) | 0.373 | 0.478 | Baseline | — | 1.00 | 66.7% | 41.3% | 2.47 s |
| Search-R1 (1-search cap) | 0.233 | 0.336 | **−0.140 [−0.190, −0.093]** | < 0.001 | 1.00 | 60.3% | 27.7% | 4.81 s |
| **Search-R1 (4-search cap)** | **0.450** | **0.563** | **+0.077 [+0.033, +0.123]** | **0.0011** | **1.88** | **81.0%** | **65.3%** | 5.44 s |

- **By question type:** Bridge (`n = 254`): RAG `0.331` → 4-cap **`0.413`** (`+8.3 pp`); Comparison (`n = 46`): RAG `0.609` → 4-cap **`0.652`**.
- **Retrieval-conditioned EM:** Given both gold paragraphs in context, RAG achieves **`58.1%`** (`n = 124`) vs. Search-R1 **`58.2%`** (`n = 196`).

---

### 2. Zero-Shot Transfer to BEIR Ad-Hoc Ranking (2,029 Queries)

Scored with `pytrec_eval`, paired t-tests, and bootstrap 95% CIs via `testbed.py score --against bm25`. Bold denotes `p < 0.05` and CI excluding 0. See [pairs/23-search-r1/results.json](pairs/23-search-r1/results.json) and [pairs/23-search-r1/error_analysis.md](pairs/23-search-r1/error_analysis.md).

| Dataset (Queries) | Search-R1 nDCG@10 | BM25 | Δ nDCG@10 vs. BM25 [95% CI] | p-value | Recall@100 (Δ) | BGE-small | Avg Valid Search | 0-Search Rate | Win / Tie / Loss |
|---|---:|---:|---|---:|---|---:|---:|---:|---|
| **SciFact** (300) | 0.677 | 0.676 | +0.001 [−0.003, +0.006] | 0.586 | 0.928 (+0.010) | 0.710 | 0.64 | 48% | 24 / 213 / 63 |
| **NFCorpus** (323) | 0.323 | 0.321 | +0.002 [−0.004, +0.009] | 0.473 | 0.254 (+0.008) | 0.340 | 1.33 | 27% | 112 / 114 / 97 |
| **ArguAna** (1,406) | **0.440** | 0.516 | **−0.075 [−0.091, −0.060]** | **< 0.001** | 0.959 (**−0.011**) | 0.606 | 1.59 | 10% | 299 / 483 / 624 |

### 3. Representative Qualitative Cases

| Role | Dataset / QID | Behavior Observed | Gold Rank (BM25 → S-R1) | Δ nDCG@10 |
|---|---|---|---|---:|
| **Hero #1** | `scifact / 1266` | 2-turn refinement splits *premenopausal vs. postmenopausal* placental weight; beats BM25, MiniLM, BGE & Cross-Encoder | **2 → 1** | **+0.369** (`1.000`) |
| **Hero #2** | `scifact / 1395` | Strips syntactic clutter into focused biomedical sub-queries, rescuing a missed paper | **69 → 10** | **+0.289** (`+59 ranks`) |
| **Synonym Win** | `nfcorpus / PLAIN-977` | Expands lay query `"crib death"` → `"sudden unexplained infant death syndrome"` | **15 → 3** | **+0.235** |
| **Query Drift Failure** | `scifact / 1344` | Turn 2 drifts to generic `"p53 and aging"`, polluting Top-10—yet still outputs `"Yes"` (QA EM ≠ ranking precision) | **2 → 7** | **−0.298** |
| **Argument Collapse** | `arguana / economy-pro03a` | Compresses full debate paragraph into `"diminishing marginal utility of wealth definition"` | **1 → 28** | **−1.000** |

---

## Interactive Local 6-System Web Demo

The local web app compares **Search-R1 + BM25** side by side against **BM25**, **all-MiniLM-L6-v2**, **bge-small-en-v1.5**, **RRF (BM25 + MiniLM)**, and **BM25 + Cross-Encoder**, rendering per-query metrics, Top-10 rankings, full `<think> → <search> → <information> → <answer>` traces, and live free-text queries.

```bash
# 1. Zero-GPU / offline rehearsal mode (uses committed fixtures, standard library only)
python3 pairs/23-search-r1/demo.py serve --fixture --port 8000

# 2. Full local SciFact 6-system mode (CPU / MPS / CUDA)
python3 -m pip install -r pairs/23-search-r1/requirements.txt
python3 -m nltk.downloader stopwords
python3 pairs/23-search-r1/demo.py prepare --datasets scifact --systems bm25 minilm bge rrf ce
python3 pairs/23-search-r1/demo.py serve --dataset scifact --device auto --port 8000
```

Open `http://127.0.0.1:8000/` in your browser. See [pairs/23-search-r1/demo.md](pairs/23-search-r1/demo.md) for the full walkthrough.

---

## Presentation Slides (15-Slide Academic Deck)

- **Static PDF:** [pairs/23-search-r1/slides.pdf](pairs/23-search-r1/slides.pdf)
- **Interactive Self-Contained HTML Deck:** [docs/index.html](docs/index.html) *(supports keyboard navigation `←`/`→`, speaker notes `N`, overview grid `O`, fullscreen `F`, and restrained comprehension animations; ready for GitHub Pages via `Settings → Pages → /docs`)*.

---

## Repository Structure

```text
search-r1-ir-evaluation/
├── README.md                              # Project overview, findings & reproducibility guide
├── requirements.txt                       # Core IR testbed dependencies
├── testbed.py                             # Shared IR evaluation harness (BEIR scoring & baselines)
├── baselines/
│   └── scores.json                        # Reference baseline metrics (BM25, MiniLM, BGE, RRF, CE)
├── docs/
│   └── index.html                         # 15-slide interactive HTML presentation (GitHub Pages ready)
└── pairs/23-search-r1/
    ├── search_r1.py                       # Search-R1 agent loop, BM25 retriever & RRF fusion engine
    ├── method.py                          # Batch runner generating BEIR Top-100 runs + JSONL traces
    ├── diagnose.py                        # Unlabeled 15-query protocol diagnosis (Base v0.2 vs Instruct)
    ├── analyze_runs.py                    # Per-query behavioral statistics & hero/failure extraction
    ├── demo.py                            # Local HTTP server for the 6-system interactive comparison UI
    ├── web/                               # Frontend assets for the local comparison UI
    ├── fixtures/                          # Offline synthetic fixtures for zero-GPU testing & rehearsal
    ├── tests/                             # Unit & contract test suite
    ├── reproduce.ipynb                    # Executed HotpotQA 300q 4-arm reproduction notebook
    ├── reproduce_summary.json             # Frozen HotpotQA summary statistics & diagnostics
    ├── results.json                       # Frozen IR 2 Shared Testbed scores (SciFact, NFCorpus, ArguAna)
    ├── error_analysis.md                  # Full per-dataset behavioral breakdown & candidate traces
    ├── demo.md                            # Live demo script & verified SciFact benchmark cases
    └── slides.pdf                         # Exported 15-slide 16:9 presentation PDF
```

---

## Running Tests & Full Reproducibility

```bash
# Run the unit test suite (zero GPU / zero network required)
python3 -m unittest discover -s pairs/23-search-r1/tests -v

# Run protocol diagnosis (15 unlabeled queries)
python3 pairs/23-search-r1/diagnose.py --help

# Run full BEIR testbed evaluation + official statistical scoring
python3 pairs/23-search-r1/method.py --datasets scifact nfcorpus arguana --device auto --resume
python3 testbed.py score pairs/23-search-r1/runs \
  --method "Search-R1 (Qwen2.5-3B-Instruct PPO) + BM25" \
  --pair 23-search-r1 --against bm25
```

---

## Credits & References

- **Original Paper:** Bowen Jin, Hansi Zeng, Zhenrui Yue, Jinsung Yoon, Sercan Arik, Dong Wang, Hamed Zamani, Jiawei Han. *Search-R1: Training LLMs to Reason and Leverage Search Engines with Reinforcement Learning.* COLM 2025 ([arXiv:2503.09516](https://arxiv.org/abs/2503.09516), [PeterGriffinJin/Search-R1](https://github.com/PeterGriffinJin/Search-R1)).
- **Pinned Checkpoint:** [`PeterJinGo/SearchR1-nq_hotpotqa_train-qwen2.5-3b-it-em-ppo`](https://huggingface.co/PeterJinGo/SearchR1-nq_hotpotqa_train-qwen2.5-3b-it-em-ppo) (`rev 67abf217620edc20058d2570f74775d3a690a9b7`).
- **Evaluation Harness:** Built on Prof. Kim Gerdes’s [M2 IR 2 Shared Testbed (`kimgerdes/ir2-testbed`)](https://github.com/kimgerdes/ir2-testbed) at Université Paris-Saclay.
