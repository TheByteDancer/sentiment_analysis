# Sentiment Analysis — A Modern Approach

**binary text classification · Bag-of-Words · TF-IDF · Random Forest · transformer embeddings · LIME**

A comprehensive rebuild of the classic IMDB sentiment-analysis pipeline. Instead of stopping at PorterStemmer + CountVectorizer + Random Forest, we walk through three pipelines side-by-side — a Bag-of-Words baseline, a strong TF-IDF + Logistic Regression, and a frozen sentence-transformer encoder + Logistic Regression — all on the [IMDB review dataset](https://www.kaggle.com/datasets/utathya/imdb-review-dataset).

> **How much accuracy do you actually buy by going from a 1980s text classifier to a modern transformer encoder — and is it worth the cost?**

The notebook is built end-to-end with **Polars** for data wrangling and **Plotly** for every chart. Models are compared on accuracy, F1, ROC-AUC, and PR-AUC, and the best model is explained per-prediction with **LIME**.

---

## TL;DR

| | |
|---|---|
| **Problem** | Classify movie reviews as positive or negative. ~75 K labelled IMDB reviews, balanced. |
| **Approach** | Three pipelines — BoW + RandomForest, TF-IDF + LogReg, frozen MiniLM + LogReg — compared on accuracy, F1, ROC-AUC, and PR-AUC. LIME for per-prediction explanations, plus a confident-error analysis. |
| **Result** | BoW + RF: **~85 %** accuracy. TF-IDF + LogReg with bigrams: **~89 %**. Frozen MiniLM + LogReg: **~90 %+**. The TF-IDF model is the best price/performance baseline; the transformer wins on harder examples (negation, paraphrase). |

---

## Why this notebook?

The temptation in any text-classification project is to skip straight to a transformer. But until you've measured a strong linear baseline, you don't know what your transformer is actually buying you. This notebook makes that comparison explicit:

| Pipeline | Train cost | Inference (CPU) | IMDB accuracy | Best for |
|----------|-----------|-----------------|---------------|----------|
| **BoW + Random Forest** | seconds | µs | ~85 % | a sanity floor — proves the signal exists in raw counts |
| **TF-IDF + Logistic Regression** | seconds | µs | ~89 % | the "production default" baseline you should always build first |
| **MiniLM (frozen) + LogReg** | minutes (one-pass embedding) | ~15–30 ms | ~90 %+ | when you need paraphrase/negation robustness without fine-tuning |

The same Logistic Regression head sits on top of TF-IDF and MiniLM, so the comparison really does isolate the value of the representation.

---

## What's in the notebook

- **Polars** for all data wrangling — lazy `scan_csv`, fast string ops, expression API
- **Plotly** for every chart — class balance, length distributions, ROC, PR, confusion matrices
- Full **EDA**: review-length distributions by class, word clouds, log-odds-distinctive tokens
- Minimal, intentional **text preprocessing** (HTML strip + whitespace normalise — no stemming, no stop-word removal)
- **Three classifier pipelines**:
  1. Bag-of-Words + Random Forest (the classic baseline)
  2. TF-IDF (1–2-grams, sublinear TF, 100 K features) + Logistic Regression
  3. Frozen `sentence-transformers/all-MiniLM-L6-v2` embeddings + Logistic Regression
- **Head-to-head evaluation** — accuracy, F1, ROC-AUC, PR-AUC, ROC curves, PR curves, confusion matrices
- **LIME** explanations on the transformer model — per-token weights for individual predictions
- **Confident-error analysis** — where does the best model fail, and why (sarcasm, mixed reviews, long reviews)
- **Production notes** — latency, batching, threshold calibration, drift monitoring

---

## Notebook structure

1. **Business Context** — why the comparison matters
2. **Setup & Imports**
3. **Data Loading & Contract** — schema, label cleaning, class distribution
4. **Exploratory Data Analysis**
   - Review-length distribution by class
   - Word clouds per sentiment
   - Most distinctive tokens by class (smoothed log-odds)
5. **Text Preprocessing** — minimal and intentional
6. **Model #1** — Bag-of-Words + Random Forest
7. **Model #2** — TF-IDF + Logistic Regression (bigrams, sublinear TF)
8. **Model #3** — Frozen MiniLM embeddings + Logistic Regression
9. **Head-to-head comparison** — metrics table, ROC, PR, confusion matrices
10. **Interpretability** — LIME on the transformer classifier
11. **Error analysis** — confident errors and common failure modes
12. **Production notes** — inference pipeline, latency, drift
13. **Takeaways & next steps**

---

## Dataset

[IMDB Review Dataset](https://www.kaggle.com/datasets/utathya/imdb-review-dataset) — ~75 K labelled movie reviews (`pos` / `neg`), with additional unlabelled reviews discarded by the loader.

Columns used:

- `review` — the full text of the review (HTML may be present)
- `label` — `pos`, `neg`, or `unsup` (we keep only `pos` / `neg`)

Place the raw file into a `data/` folder at the repository root:

```
sentiment_analysis/
├── sentiment_analysis.ipynb
├── README.md
├── LICENSE
├── requirements.txt
├── .gitignore
└── data/
    └── imdb_master.csv      # not tracked by git
```

---

## Getting started

### Requirements

- Python 3.10+
- `polars` ≥ 1.0
- `plotly`
- `scikit-learn`
- `sentence-transformers`
- `wordcloud`
- `lime`
- `pillow`
- `numpy`
- `jupyter`

### Install

```bash
pip install -r requirements.txt
```

### Run

```bash
jupyter notebook sentiment_analysis.ipynb
```

> **Note:** the first run downloads the `all-MiniLM-L6-v2` sentence-transformer model (~80 MB) from Hugging Face. Embedding the train + test split (~75 K reviews) takes a few minutes on CPU.

---

## Headline results

| Model | Accuracy | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|
| BoW + Random Forest | ~0.85 | ~0.85 | ~0.93 | ~0.93 |
| TF-IDF + LogReg (1–2-grams, sublinear TF) | **~0.89** | **~0.89** | **~0.96** | **~0.96** |
| Frozen MiniLM + LogReg | **~0.90+** | **~0.90+** | **~0.97** | **~0.97** |

Top take-aways:

- **TF-IDF + LogReg is shockingly strong** — bigrams capture negation (`not good`, `very bad`) and the linear head is interpretable.
- **The transformer wins on the hard tail** — paraphrase, synonym, and partial-negation cases that lexical models miss.
- **LIME** confirms the classifier is responding to plausibly meaningful tokens, not surface artefacts (e.g., HTML residue, dataset-specific quirks).

---

## Design choices worth highlighting

- **Polars over pandas** — lazy `scan_csv` for the 130 MB CSV, vectorised string ops for cleaning, expression-based feature engineering.
- **Minimal preprocessing** — strip HTML and normalise whitespace. **No stemming**, **no stop-word removal**: stemming destroys signal (`amazing` → `amaz`), and good stop-words like `not` are exactly what bigrams need.
- **TF-IDF with `(1, 2)` n-grams + `sublinear_tf=True`** — bigrams add negation handling almost for free; sublinear TF stops over-frequent words from dominating.
- **Same LogReg head on TF-IDF and MiniLM** — isolates the value of the representation and removes "did the classifier change?" as a confound.
- **Frozen encoder, not fine-tuned** — this is the cheapest possible way to use a transformer in production. No GPU required at training time. We use `normalize_embeddings=True` so the LogReg head sees unit vectors.
- **PR curves alongside ROC** — IMDB is balanced, so ROC suffices, but PR is what generalises if you ever apply the same code to a skewed problem.
- **LIME on the transformer**, not on TF-IDF — TF-IDF coefficients already give global interpretability for free; LIME's value is explaining the *opaque* model.

---

## Limitations & next steps

- **Single dataset, single domain** — IMDB is long-form, English movie reviews. Performance won't transfer cleanly to short-form (tweets) or other domains without re-evaluation.
- **Frozen encoder, not fine-tuned** — full fine-tuning of MiniLM (or a larger encoder like `roberta-base`) would close the remaining ~5–8 % gap to SOTA, at the cost of needing a GPU.
- **Binary labels only** — real-world sentiment is often three-way (positive / neutral / negative) or finer-grained (1–5 stars). Multi-class with the same recipe is straightforward.
- **No calibration step** — the LogReg probabilities are decent out of the box but not formally calibrated (Platt / isotonic).
- **No drift monitoring** — production deployment would need rolling vocabulary checks for TF-IDF and embedding-distribution checks for MiniLM.

---

## License

Licensed under the **Apache License 2.0** — see [LICENSE](LICENSE) for the full text.

Copyright © 2026 Aryan Gupta.
