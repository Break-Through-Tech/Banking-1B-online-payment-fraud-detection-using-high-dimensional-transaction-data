# Fraud Risk Demo (Streamlit)

**Live app: [https://banking1b.streamlit.app/](https://banking1b.streamlit.app/)**

A small, working prototype of the Banking 1B fraud model: it scores card-not-present transactions, explains each score with SHAP, and shows the alert workload a fraud team would face. It is the "demonstration prototype capable of scoring sample transactions" from the project brief.

The app uses the **frozen final model** (LightGBM, 537 features) and real transactions from the **holdout period** (the last 10% of the data, which no model saw during development).

## Pages

| Page | What it shows |
|---|---|
| **Home** | Final holdout results and how the pipeline works |
| **1 · Score a transaction** | Draw a fraud or legitimate holdout payment; the model scores it live and lists the top reasons (SHAP), with a risk band: *Low*, *Review* (top 5%), *High* (top 1%) |
| **2 · Review queue** | Slide the review budget (0.5–20% of payments) and see alerts per day, fraud caught, precision, legitimate alerts per fraud, and fraud dollars caught |
| **3 · Model performance** | Final model vs XGBoost, neural network and logistic regression; precision-recall curves; weekly stability; segment results; global SHAP |

## Run locally

From the **repository root** (so Streamlit picks up the brand theme in `.streamlit/config.toml`):

```bash
pip install -r fraud-system/app/requirements.txt
streamlit run fraud-system/app/Home.py
```

The model file (`model/artifacts/lightgbm_final.txt`) and the demo bundle (`app/demo/`) are committed, so the app runs straight after cloning — no Kaggle download needed.

## Deploy on Streamlit Community Cloud

1. Sign in at [share.streamlit.io](https://share.streamlit.io) with GitHub.
2. **Create app → Deploy a public app from GitHub**.
3. Repository: this repo · Branch: `main` · Main file path: `fraud-system/app/Home.py`.
4. Advanced settings → Python 3.11 (recommended). Deploy.

The team's hosted app is deployed from a personal fork (Streamlit requires admin rights on the source repo); click **Sync fork** on the fork after changes to `main` to redeploy. Community Cloud installs `fraud-system/app/requirements.txt` (the file next to the entry point) and applies the theme from `.streamlit/config.toml` at the repo root. If the repository belongs to a GitHub organization, an org owner may need to approve Streamlit's access; deploying from a personal fork works the same way.

## Rebuild the model and the demo bundle

Only needed if the features or model change. Requires the feature tables from `notebooks/BTT_Mastercard_Feature_Engineering_Final.ipynb` (`outputs/feature_engineering/fe_final_v1/`).

```bash
.venv/bin/python fraud-system/model/train_trees.py       # LightGBM tuning + freeze, comparison models, holdout scoring
.venv/bin/python fraud-system/model/train_nets.py        # neural networks (separate process: PyTorch/LightGBM OpenMP clash on macOS)
.venv/bin/python fraud-system/model/build_demo_bundle.py # results.json + demo parquet files for the app
```

The full analysis (tables, figures, interpretation) is in `notebooks/BTT_Mastercard_Final_Evaluation.ipynb`.

## Folder layout

```
fraud-system/
  app/
    Home.py                      landing page
    pages/                       scorer, review queue, model performance
    core.py                      theme, cached loaders, SHAP explanations, plain-English feature names
    demo/                        results.json, holdout_scores.parquet, transactions.parquet (3,000 holdout rows)
    assets/                      Break Through Tech logo
    requirements.txt             app-only dependencies
  model/
    common.py                    paths, data loading, the team's evaluate() metrics
    train_trees.py               LightGBM / XGBoost / logistic regression; tuning, freeze, holdout
    train_nets.py                MLP with category embeddings; holdout
    build_demo_bundle.py         writes app/demo/
    artifacts/lightgbm_final.txt the frozen final model
```

## Scope and limits

This is a research prototype. Scores come from a batch-trained model on the public IEEE-CIS (Vesta) dataset, whose features are anonymized, time is a relative offset, and labels follow the dataset's own rules. A production system would add a streaming scoring path, monitoring for drift, retraining on analyst-confirmed labels, and fairness and latency checks. The earlier plan for Kafka, Spark and Airflow components was dropped to keep the demo simple; Salamot's original system design and per-person plan are kept in [README-Salamot.md](README-Salamot.md).
