# FINSEARCH — Intelligent Financial Information Retrieval & Ranking System

An end-to-end financial document search, multi-model comparison, and learning-to-rank platform built on the **FiQA (BEIR)** benchmark. Combines lexical retrieval (**Boolean**, **TF-IDF**, **BM25**), dense semantic search (**Sentence-Transformers `all-MiniLM-L6-v2`**), **Reciprocal Rank Fusion (RRF)** hybrid retrieval, and a **LightGBM LambdaMART** re-ranker — served through a black-and-orange **Gradio 6 + Tailwind CSS + Plotly** dashboard with state-driven mascot storytelling.

![Python](https://img.shields.io/badge/Python-3.11-FF8C00?style=flat-square&logo=python&logoColor=white)
![Gradio](https://img.shields.io/badge/Gradio-6.x-FF8C00?style=flat-square)
![LightGBM](https://img.shields.io/badge/LightGBM-LambdaMART-22C55E?style=flat-square)
![Dataset](https://img.shields.io/badge/Benchmark-FiQA_(BEIR)-171717?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-BDBDBD?style=flat-square)

---

## Key Highlights

- **6 Retrieval & Ranking Pipelines:** Boolean (`AND`/`OR`), TF-IDF, BM25 (Okapi), Semantic (`all-MiniLM-L6-v2`), Hybrid RRF (`w_BM25 = 1`, `w_SBERT = 5`, `k = 60`), and two-stage **Hybrid + LambdaMART**.
- **Significant ML Ranking Gains:** LambdaMART achieves **nDCG@10 = 0.4047** on the FiQA test split (**648** queries) — **+85.7% vs BM25** and **+10.0% vs SBERT** (both *p* < 10⁻⁹, paired *t*-test).
- **Dual Search Modes in One Dashboard:**
  - **Customer Mode (Default):** Clean **Smart Search** experience powered automatically by `Hybrid + LambdaMART`, with plain-language explanations and zero algorithm jargon.
  - **Research Mode (Advanced):** Full access to all 6 algorithms, Boolean operator toggle, Top-K slider (`1–10`), live algorithm explanations, and hover tooltips for controlled experiments.
- **Interactive Analysis:** Side-by-side **Compare** tab (Plotly normalized score decay & Jaccard overlap heatmap) and **Evaluation** tab (real saved metrics, `@10`/`@100` charts, per-query win/tie/loss breakdown, live paired *t*-tests, and error analysis cards).
- **Frameless State-Driven Storytelling:** 12 transparent pencil-sketch bank employee poses rendered directly on the `#0B0B0B` dark canvas, reacting dynamically to live Gradio states (`welcome`, `query_entered`, `searching`, `search_success`, `no_results`, `search_error`, `comparing`, `evaluation_ready`, `evaluating`, `evaluation_complete`, `best_model_identified`, `evaluation_error`).

---

## System Architecture

```mermaid
flowchart LR
    A["FiQA Dataset\n(57,638 Docs)"] --> B["Cleaning & Tokenization\n(data_cleaning / preprocessing)"]
    B --> C["Lexical Retrieval\nBoolean • TF-IDF • BM25"]
    B --> D["Dense Retrieval\nall-MiniLM-L6-v2"]
    C --> E["Hybrid Retrieval\nRRF (k=60, w=1:5)"]
    D --> E
    C --> F["Feature Engineering\n(8 Ranking Features)"]
    D --> F
    F --> G["LightGBM LambdaMART\nRe-Ranker"]
    E --> H["Evaluation & Error Analysis\nnDCG • MAP • MRR • t-Test"]
    G --> H
    G --> I["FINSEARCH Gradio Dashboard\nSearch • Compare • Evaluation"]
    H --> I
```

---

## Dataset — FiQA (BEIR)

Downloaded automatically from the BEIR benchmark repository (`fiqa.zip`):

| Split | Unique Queries | Relevance Pairs (`qrels`) | Usage |
| :--- | :---: | :---: | :--- |
| **Corpus** | — | 57,638 documents | Shared document collection |
| **Train** | 5,500 | 14,166 | LambdaMART training |
| **Dev** | 500 | 1,238 | Early stopping & RRF weight tuning |
| **Test** | 648 | 1,706 | Final evaluation & significance testing |

---

## Retrieval & Ranking Techniques

| Technique | Description |
| :--- | :--- |
| **Boolean Retrieval** | Inverted-index exact term matching supporting `AND` (all terms) and `OR` (any term), with NLTK stopword removal. Unranked. |
| **TF-IDF** | `TfidfVectorizer` with sublinear term frequency scaling and cosine similarity ranking. |
| **BM25 (Okapi)** | Classic probabilistic keyword scoring (`rank_bm25.BM25Okapi`) with term saturation and length normalization. |
| **Semantic Retrieval** | Dense embeddings encoded via `all-MiniLM-L6-v2` (L2-normalized, cached at `models/embeddings/corpus_minilm.npy`), scored by dot product. |
| **Hybrid Retrieval** | Reciprocal Rank Fusion (RRF, `k = 60`) combining BM25 (`weight = 1`) and Semantic (`weight = 5`) top-100 candidate lists. |
| **Hybrid + LambdaMART** | Two-stage Learning-to-Rank pipeline re-ranking the union of BM25 top-100 and Semantic top-100 candidates using `lightgbm.LGBMRanker(objective="lambdarank")`. |

### LambdaMART Feature Vector (8 features per query–document pair)

Implemented in [`src/ranking/feature_engineering.py`](src/ranking/feature_engineering.py):
1. BM25 score
2. TF-IDF cosine similarity score
3. Dense semantic cosine similarity (`all-MiniLM-L6-v2`)
4. BM25 reciprocal rank (`1 / rank` if in top-100, else `0`)
5. Semantic reciprocal rank (`1 / rank` if in top-100, else `0`)
6. Query term overlap ratio (`|Q ∩ D| / max(|Q|, 1)`)
7. Document token length
8. Query token length

---

## Experimental Results (FiQA Test Split — 648 Queries)

All metrics are produced by [`src/evaluation/model_comparison.py`](src/evaluation/model_comparison.py) and saved to [`results/comparison/test_results.csv`](results/comparison/test_results.csv). No synthetic scores are used anywhere in the application.

| Model | nDCG@10 | nDCG@100 | MAP@10 | MAP@100 | Recall@10 | Recall@100 | P@10 | P@100 | MRR@10 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| TF-IDF | 0.17810 | 0.24099 | 0.12651 | 0.13971 | 0.24373 | 0.48520 | 0.05494 | 0.01168 | 0.21279 |
| BM25 | 0.21793 | 0.26859 | 0.16115 | 0.17242 | 0.27840 | 0.47367 | 0.06204 | 0.01120 | 0.27190 |
| SBERT | 0.36801 | 0.43857 | 0.29070 | 0.30877 | 0.44131 | 0.70606 | 0.10448 | 0.01778 | 0.44340 |
| Hybrid (RRF) | 0.37323 | 0.44108 | 0.29158 | 0.30967 | 0.45433 | 0.70606 | 0.10818 | 0.01778 | 0.44586 |
| **LambdaMART** | **0.40470** | **0.47153** | **0.32386** | **0.34198** | **0.47766** | **0.72504** | **0.11296** | **0.01830** | **0.48344** |

![Model Comparison on FiQA Test Split](results/graphs/model_comparison.png)

### Statistical Significance (Paired *t*-Test on Per-Query nDCG@10)

| Comparison | Mean Δ nDCG@10 | *p*-value | Significance (*α* = 0.05) |
| :--- | :---: | :---: | :---: |
| LambdaMART vs TF-IDF | +0.2266 | `6.2171e-63` | Significant |
| LambdaMART vs BM25 | +0.1868 | `2.3362e-49` | Significant |
| LambdaMART vs SBERT | +0.0367 | `2.2794e-10` | Significant |
| LambdaMART vs Hybrid | +0.0315 | `2.7996e-10` | Significant |

### Error Analysis Summary (`LambdaMART` vs `SBERT`)

From [`src/analysis/error_analysis.py`](src/analysis/error_analysis.py) and [`results/evaluation/error_cases.csv`](results/evaluation/error_cases.csv):
- **Improved queries:** 193 / 648
- **Regressed queries:** 106 / 648
- **Tied queries:** 349 / 648
- **Zero relevant docs in LambdaMART Top-10:** 200 / 648

---

## FINSEARCH Frontend Dashboard

Built as a **one-page black (`#0B0B0B`) & orange (`#FF8C00`) dashboard** using **Gradio 6**, **Tailwind CSS** (with `preflight: false` + offline fallback CSS), and **Plotly**:

1. **Search Tab**
   - **Customer Mode (default):** Simple query box, orange Search button, sample query pills, and **Smart Search** badge automatically executing `Hybrid + LambdaMART`.
   - **Research Mode (advanced):** Toggle to reveal all 6 retrieval techniques, Boolean `AND`/`OR` switch, Top-K slider, dynamic algorithm descriptions, and hover tooltips.
   - Expandable document cards displaying rank badge, Doc ID, retrieval label, score (or `Unranked Match`), snippet, and full passage toggle.
2. **Compare Tab**
   - Runs one shared query across any combination of the 6 methods with shared encoding.
   - Displays unique vs shared document KPIs, side-by-side ranked columns (`Shared`/`Unique` tags), **Normalized Score Decay** line chart, and **Top-K Jaccard Overlap** heatmap.
3. **Evaluation Tab**
   - Displays real saved FiQA test-split metrics — hero winner banner (**LambdaMART**), KPI cards, `@10`/`@100` grouped bar chart, per-query win/tie/loss stacked chart, highlighted table, live paired *t*-tests, and biggest gain/loss error cards.

---

## Project Structure

```text
financial-information-retrieval-ranking/
├── dataset/
│   ├── raw/fiqa/                      # Downloaded FiQA corpus, queries, qrels (gitignored)
│   └── processed/                     # Cached dev run JSONs (gitignored)
├── models/
│   ├── embeddings/
│   │   └── corpus_minilm.npy          # Cached MiniLM corpus embeddings (gitignored)
│   └── trained/
│       └── lambdamart.txt             # Trained LightGBM LambdaMART model (gitignored)
├── src/
│   ├── data/
│   │   ├── download_dataset.py        # Downloads FiQA from BEIR
│   │   ├── data_loader.py             # Loads train / dev / test splits
│   │   ├── data_cleaning.py           # HTML unescaping & whitespace cleanup
│   │   └── preprocessing.py           # Lowercase alphanumeric tokenization
│   ├── retrieval/
│   │   ├── boolean_retrieval.py       # Inverted index Boolean AND/OR search
│   │   ├── tfidf_retrieval.py         # Sublinear TF-IDF retrieval
│   │   ├── bm25_retrieval.py          # BM25Okapi retrieval
│   │   ├── semantic_retrieval.py      # all-MiniLM-L6-v2 dense retrieval & caching
│   │   └── hybrid_retrieval.py        # RRF hybrid fusion (dev tuning)
│   ├── ranking/
│   │   ├── feature_engineering.py     # 8-feature candidate builder (FeatureBuilder)
│   │   └── lambdamart.py              # LightGBM LGBMRanker training script
│   ├── evaluation/
│   │   ├── metrics.py                 # BEIR nDCG / MAP / Recall / P / MRR wrapper
│   │   └── model_comparison.py        # Full test evaluation & paired t-tests
│   └── analysis/
│       ├── visualization.py           # Matplotlib comparison bar chart
│       └── error_analysis.py          # Per-query gain/loss CSV export
├── frontend/
│   ├── app.py                         # FINSEARCH Gradio 6 + Plotly dashboard
│   ├── style.css                      # Black & orange theme + Tailwind fallbacks
│   └── assets/mascot/                 # 12 frameless transparent character PNGs
├── results/
│   ├── comparison/
│   │   ├── test_results.csv           # Real FiQA test-split metrics
│   │   └── per_query_ndcg10.csv       # Per-query nDCG@10 scores (648 queries)
│   ├── evaluation/
│   │   └── error_cases.csv            # Top 5 gains & top 5 losses
│   └── graphs/
│       └── model_comparison.png       # Static evaluation bar chart
├── .gitignore
├── requirements.txt
├── LICENSE
└── README.md
```

---

## Getting Started

> Run all commands from the repository root (`financial-information-retrieval-ranking/`).

### 1. Clone & Set Up Virtual Environment (Windows PowerShell)

```powershell
git clone https://github.com/Sampath2905/financial-information-retrieval-ranking.git
cd financial-information-retrieval-ranking

python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Download the FiQA Dataset & NLTK Stopwords

```powershell
python src/data/download_dataset.py
python -c "import nltk; nltk.download('stopwords')"
```

### 3. Generate Embeddings & Train LambdaMART

> *Note:* Encoding all 57,638 FiQA documents with `all-MiniLM-L6-v2` on CPU takes roughly 20–30 minutes the first time; the output is cached to `models/embeddings/corpus_minilm.npy` and reused by every downstream script.

```powershell
# Encode & cache corpus embeddings (runs semantic dev evaluation)
python src/retrieval/semantic_retrieval.py

# Train LightGBM LambdaMART ranker -> models/trained/lambdamart.txt
python src/ranking/lambdamart.py
```

### 4. *(Optional)* Re-run Evaluation, Charts & Error Analysis

```powershell
python src/evaluation/model_comparison.py
python src/analysis/visualization.py
python src/analysis/error_analysis.py
```

### 5. Launch the FINSEARCH Dashboard

```powershell
python frontend/app.py
```

Open **`http://127.0.0.1:7860`** in your browser.  
*(Optional: set `$env:GRADIO_SERVER_PORT = "8080"` before launching to use a different port.)*

---

## Reproducibility & Git Notes

Large artifacts are intentionally excluded via [`.gitignore`](.gitignore):
- `dataset/raw/` and `dataset/processed/`
- `models/embeddings/` (`corpus_minilm.npy`, ~88 MB)
- `models/trained/` (`lambdamart.txt`)
- `.venv/`, `logs/`, and `__pycache__/`

Follow steps 2–3 above after cloning to regenerate the dataset, cached embeddings, and trained ranker locally.

---

## License

Licensed under the [MIT License](LICENSE) — © 2026 Sampath Naik Mudavath.
