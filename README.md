# Review Intelligence

Review Intelligence turns Amazon customer reviews into sentiment predictions and product buying guides. The project will group related products into 4–6 categories and generate one article per category using customer feedback.

**Status** · US-01 — Repository setup. The workflow below describes the planned implementation.

## Dataset

Download [Consumer Reviews of Amazon Products](https://www.kaggle.com/datasets/datafiniti/consumer-reviews-of-amazon-products/data) and extract `1429_1.csv` into `data/raw/`. Use this file alone to avoid overlap across the three source files.

Ratings supply the training labels. Reviews with 1–2 stars are negative, 3 stars neutral and 4–5 stars positive. The classifier receives only the review text.

## Development setup

Install [uv](https://docs.astral.sh/uv/) and run these commands from the repository root once the project dependencies are declared in `pyproject.toml`.

```bash
uv sync
uv run jupyter lab
```

## Notebook workflow

Run the notebooks in order from `notebooks/`.

| Notebook | Output |
| --- | --- |
| 01_data_exploration.ipynb | Cleaned reviews, sentiment labels and data quality findings |
| 02_sentiment_analysis.ipynb | Saved TF-IDF classifier, test metrics and confusion matrix |
| 03_product_clustering.ipynb | Named product groups and review-to-category mapping |
| 04_generative_ai.ipynb | Prompt comparison and verified category articles |

Compare Logistic Regression and Linear SVM against a majority-class baseline using validation macro F1. Keep duplicate review texts in the same split. Report held-out accuracy, per-class precision, recall and F1, plus a confusion matrix.

## Streamlit app

Once the app and `models/sentiment_pipeline.joblib` are available, run the following command from the repository root.

```bash
uv run streamlit run app.py
```

Enter a review to see its predicted sentiment. The category articles summarize recurring strengths and complaints using ratings, review counts and supporting review excerpts.

## Repository layout

- `data/raw/` and `data/processed/` hold source and cleaned data.
- `src/review_intelligence/` contains reusable Python modules.
- `tests/` covers preprocessing and prediction behavior.
- `models/` holds trained pipelines.
- `articles/` holds generated recommendations.
- `reports/figures/` and `reports/metrics/` hold evaluation outputs.

Commit `pyproject.toml`, `uv.lock` and `.python-version`. Keep local datasets, credentials and `.venv/` out of Git.
