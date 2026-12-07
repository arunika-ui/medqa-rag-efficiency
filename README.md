# Does Retrieval Configuration Matter for Medical QA?

**A controlled study of the retrieval stage of RAG on MedQA-USMLE**

Arunika Jain, Ishanika Singh, Vijay Hasanpuri · Manipal University Jaipur
Submitted to **IEEE NICE–TEAS ASIA 2026** (under review)

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![FAISS](https://img.shields.io/badge/FAISS-0467DF)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-green)

## What this is

Retrieval-augmented generation (RAG) answers a question by first searching a document collection. This
project studies that **search step** for medical question answering. It asks how chunk size, search method,
query wording, index type and the amount of text kept affect whether the retrieved textbook passages
actually help answer a question.

## Key idea

Earlier comparisons judged answers by how *similar* they sound to a reference answer. Here every question
is a real **4-option USMLE exam question**, so each answer is simply right or wrong. A simple, **non-AI
evidence reader** picks the option best supported by the retrieved passages, so the results measure the
search alone. A **random-passages control** shows whether retrieval helps beyond just adding text.

## Data

| | |
| --- | --- |
| Questions | MedQA-USMLE, 4-option: **1,272 dev** (all setting choices) and **1,273 test** (run once at the end) |
| Corpus | 18 English medical textbooks, **12.9M words**, cut into ~38k chunks of ~512 tokens |
| Leakage audit | 13-gram check of every dev and test question against the textbooks: **0 matches** |

## Main results

Test set, n = 1,273, chance = 25%. Accuracy is **tie-free**: when two or more options tie for the best score, the
question gets 1/n credit if the right answer is among the n tied options (this removes random tie-break luck).
Full table: [`results/tieaware_test.csv`](results/tieaware_test.csv).

| Configuration | Test accuracy | vs. random passages (Holm) |
| --- | --- | --- |
| Random passages (control) | 24.2% | — |
| BM25, question only | 27.1% | p = 0.16, no better than the control |
| BM25, question + answer options | **31.4%** | p < 0.001 |
| BM25, MetaMap phrases + options | 31.3% | p < 0.001 |
| Hybrid BM25 + LSA fusion | 31.3% | p < 0.001 |
| Per-option scoring (each option scored with its own search) | **34.4%** | p < 0.001 |

- **Putting the answer options into the search** is the change that makes retrieval useful.
- **Hybrid search, MetaMap phrases and score weighting** did not beat plain BM25; **multi-query fusion** was worse (29.0%, p = 0.012). Per-option scoring was better (p = 0.015).
- **Dropping the weakest 60%** of retrieved text cost no accuracy (31.9% vs. 32.1%).
- **HNSW** index: about **18× faster** than exact search with almost no loss; **IVF-PQ** is **15× smaller**.
- **Coverage is the limit.** On 60 dev questions (398 passages, LLM-graded in two blind passes, Cohen's κ = 0.82),
  even three search methods combined found a passage that fully supports the answer for only 45% of them.

Older files (`results/main_table.*`, `RESULTS.md`) report accuracy with random tie-breaking; the paper and this
table use tie-free accuracy. The per-question predictions are identical in both.

![Test accuracy](figures/fig1_test_accuracy.png)

| Context budget | Index trade-off |
| --- | --- |
| ![](figures/fig2_context_budget.png) | ![](figures/fig3_index_tradeoff.png) |

## Repository structure

| File | Purpose |
| --- | --- |
| `lib.py` | Shared helpers: data loading, metrics, statistical tests (McNemar, bootstrap) |
| `bm25.py` | BM25 implementation |
| `prep.py` | Cuts the textbooks into chunks (256 / 512 / 1,024-token windows) |
| `leakage.py` | 13-gram audit: checks no exam question is copied into the textbooks |
| `exp1_sparse.py` | BM25 experiments: query wording, chunk size, k1 × b parameter grid |
| `exp2_dense_index.py` | LSA dense retrieval, FAISS index comparison (Flat, HNSW, IVF, IVF-PQ), similarity metrics |
| `exp3_answer.py` | End-to-end accuracy with the evidence reader, all configurations, dev and test |
| `analyze.py` | Results table with random tie-breaking (first analysis) |
| `analyze_tiefree.py` | Final results table: tie-free accuracy, bootstrap CIs, permutation tests, Holm correction |
| `analyze_labels.py` | Relevance-label metrics (P@3, Hit@3, MRR, nDCG) |
| `figures_v2.py` | Paper figures (tie-free accuracy) |
| `demo/app.py`, `demo/engine.py` | Demo app (Streamlit) and the search engine it uses, identical to the experiments |
| `audit_paper.py` | Re-computes every number in the paper from `results/` and checks the LaTeX source (`python audit_paper.py main.tex`) |
| `label/` | Relevance grades 0/1/2 per (question, chunk): `labels.txt` (pass 1), `labels_pass2.txt` (blind pass 2), `labels_adjudication.txt` (third grade for the 35 disagreements), `labels_final.txt` (majority vote, used in the paper); `meta.json` says which retriever returned each chunk. Grading sheets are not included because they contain textbook text |
| `results/` | All result CSV/JSON/log files (chunk IDs only, no textbook text) |
| `RESULTS.md` | Written summary of every experiment |
| `stage2_llm.py`, `analyze_stage2.py`, `stage2_colab.ipynb` | Next stage: a real LLM reader (Qwen2.5-3B on a free Colab GPU, or any OpenAI-compatible API). Implemented, not run yet |

## Getting the data

The questions and textbooks are **not included** in this repository; they are distributed under the
MedQA research licence.

1. Download MedQA from the official repository: **[github.com/jind11/MedQA](https://github.com/jind11/MedQA)**
   (follow its link to `data_clean`).
2. Point the code to it:

```bash
export MEDQA_DIR=/path/to/data_clean
```

Never commit `data/`, chunk files or textbook text. The `.gitignore` excludes them.

## Demo app

A small Streamlit app lets you try the search on any MedQA question (or one you type), change the
search settings, and see the retrieved passages and the answer the evidence selector picks. A second tab
re-runs all settings live on the test questions, so the results can be checked during a presentation.

```bash
pip install -r requirements.txt
export MEDQA_DIR=/path/to/data_clean
python prep.py                  # once: builds the textbook chunks
streamlit run demo/app.py       # opens in the browser; the first start builds the index (about a minute)
```

`python demo/engine.py --check` re-runs four settings on all 1,273 test questions and confirms the demo gives
exactly the paper's numbers (27.1%, 31.4%, 31.9%, 34.4%).

| Try a question | Compare settings live |
| --- | --- |
| ![Demo: try a question](docs/demo_try.png) | ![Demo: compare settings](docs/demo_compare.png) |

## How to run

```bash
pip install -r requirements.txt
export MEDQA_DIR=/path/to/data_clean

python prep.py && python leakage.py
python exp1_sparse.py && python exp2_dense_index.py
python exp3_answer.py dev 1.5 0.75 && python exp3_answer.py test 1.5 0.75
python analyze_tiefree.py && python analyze_labels.py && python figures_v2.py
```

Stage 2 (LLM reader): open `stage2_colab.ipynb` in Google Colab.

## Status

- **Retrieval study:** complete.
- **Demo app:** working (`streamlit run demo/app.py`).
- **LLM stage:** implemented, not yet run.
- **Paper:** under review.

## Use of AI tools

AI tools (Anthropic Claude) assisted with writing the code, with grading the relevance labels (two blind LLM passes plus a third grade for disagreements; no human annotator), and with drafting the paper. Every number in the paper is re-computed from `results/` by `audit_paper.py`.

## Citation

```bibtex
@inproceedings{jain2026retrieval,
  title     = {Does Retrieval Configuration Matter for Medical {QA}? A Controlled Retrieval-Stage Study of {RAG} on {MedQA-USMLE}},
  author    = {Jain, Arunika and Singh, Ishanika and Hasanpuri, Vijay},
  booktitle = {IEEE NICE--TEAS ASIA 2026 (under review)},
  year      = {2026}
}
```

## Licence

Code: [MIT](LICENSE). The MedQA dataset and textbooks have their own terms.
