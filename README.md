# Online Payment Fraud Detection Using High-Dimensional Transaction Data

**Banking 1B · Break Through Tech AI Studio, Fall 2026 · Challenge project with Mastercard**

We predict which online card payments are fraudulent. We ranked 590,540 real e-commerce transactions (IEEE-CIS / Vesta) so a fraud team reviewing a fixed share of payments catches as much fraud as possible, and we tested whether a customer's transaction history makes that ranking better.

**Final deliverables:** [Final report (PDF)](markdowns/Banking1B_Final_Report.pdf) · [Final presentation (PDF)](markdowns/Banking1B_Final_Presentation.pdf) / [PowerPoint](markdowns/Banking1B_Final_Presentation.pptx) · [Final evaluation notebook](notebooks/BTT_Mastercard_Final_Evaluation.ipynb) · **[Live demo](https://banking1b.streamlit.app/)** ([code](fraud-system/))

The submitted versions of the report and slides are also collected in [final-presentation/](final-presentation/).

---

### 👥 **Team Members**

| Name | GitHub Handle | Contribution |
|---|---|---|
| Kyaw Thi (Eric) Ha | [@KTH-Sys](https://github.com/KTH-Sys) | EDA (memory use, time gaps, redundant V features, amount bands); chronological split, email/device features, frequency encoding, account history, missingness counts, leakage checks. Small neural networks with categorical embeddings. Final model tuning, holdout evaluation, SHAP explanations, Streamlit demo, final report and presentation. |
| Salamot Fakoya (Sal) | [@Sal-Fakoya](https://github.com/Sal-Fakoya) | Hypothesis-driven EDA and notebook consolidation; second account key, distinct-value history, missingness-block flags, reduced-V features, neural-net inputs, signal checks, KS tables, per-run configuration; system architecture plan for the prototype ([original design](fraud-system/README-Salamot.md)). Final model tuning, holdout evaluation, SHAP explanations, Streamlit demo, final report and presentation. |
| Jean Cho | [@jan-039](https://github.com/jan-039) | Device-family features, frequency encoding, missingness-profile clustering; independent regularized logistic-regression pipeline and review-threshold analysis. Final model tuning, holdout evaluation, SHAP explanations, Streamlit demo, final report and presentation. |
| Jennifer Perez-Juarez | [@Jenpj234](https://github.com/Jenpj234) | Out-of-time target encoding and stability checks; new-device/email/address flags, velocity, account amount statistics, repeated-amount features; baseline modeling notebook (LightGBM, XGBoost, feature ablations, leakage test, decision log). Final model tuning, holdout evaluation, SHAP explanations, Streamlit demo, final report and presentation. |
| Salvador Frias | [@salvadorfrs5](https://github.com/salvadorfrs5) | Kaggle-discussion research; `id_14` time zone as a category, sub-cent amount flags, time, frequency, device and V-reduction ideas; XGBoost baseline. Final model tuning, holdout evaluation, SHAP explanations, Streamlit demo, final report and presentation. |
| Susie Marrero | [@aldaneeeee](https://github.com/aldaneeeee) | Feature engineering on amount, time, missingness, email, device, frequency and account history; 7-day and 30-day velocity windows. Final model tuning, holdout evaluation, SHAP explanations, Streamlit demo, final report and presentation. |
| Bianca Blevins | [@nahible](https://github.com/nahible) | Assigned to the logistic-regression baseline and comparison of model outputs (October task plan). Final model tuning, holdout evaluation, SHAP explanations, Streamlit demo, final report and presentation. |

Detailed attribution is recorded in each notebook (the EDA, the feature-engineering team table, and the "Work by" labels in the combined baseline notebook).

---

## 🎯 **Project Highlights**

- Built a **leakage-safe pipeline** on 590,540 labeled transactions: a chronological 80/10/10 split, every choice made on validation data, and a **final holdout scored exactly once**.
- Final model, **tuned LightGBM on 537 features**: **holdout average precision 0.589** (random ranking = 0.038), ROC-AUC 0.918, F1 0.53. It beat XGBoost (0.568), a neural network with categorical embeddings (0.519) and logistic regression (0.472) on the same rows.
- At an alert threshold frozen on validation, it caught **65% of fraud cases and 60% of fraud dollars** with **1.5 legitimate alerts per fraud caught** (false-positive rate 3.8%).
- Answered the challenge's research question: **explicit account-history features add no measurable lift** (ΔAP −0.000, 95% CI −0.007 to +0.007), because the raw count and time-delta columns already encode account history.
- Shipped **SHAP explanations** for every score and a **[live Streamlit prototype](https://banking1b.streamlit.app/)** that scores real holdout transactions.

---

## 👩🏽‍💻 **Setup and Installation**

### Repository structure

```
├── README.md
├── requirements.txt              # Python packages for the notebooks and training scripts
├── scripts/download_data.sh      # downloads the Kaggle data into data/
├── kaggle_auth.py                # reads Kaggle credentials from env vars, .env or ~/.kaggle
├── data/                         # raw Kaggle CSVs (gitignored)
├── notebooks/                    # EDA → feature engineering → baselines → final evaluation
├── fraud-system/
│   ├── model/                    # final training scripts, shared evaluate(), frozen model
│   │   └── artifacts/lightgbm_final.txt
│   └── app/                      # Streamlit demo (Home.py, pages/, core.py, demo/ data bundle)
├── final-presentation/           # submitted report and slides
├── docs/figures/                 # figures used in this README
├── markdowns/                    # report, slides, explainers and progress updates (PDF/PPTX/MD)
│   └── latex/                    # LaTeX sources and figure scripts for the report and slides
└── outputs/                      # feature tables, predictions, logs (created by the pipeline; gitignored)
```

### Option A: run the demo only (no dataset needed)

The frozen model and a 3,000-transaction demo sample are committed, so the app runs straight after cloning.

1. Clone the repository and create a virtual environment:
   ```bash
   git clone https://github.com/Break-Through-Tech/Banking-1B-online-payment-fraud-detection-using-high-dimensional-transaction-data.git
   cd Banking-1B-online-payment-fraud-detection-using-high-dimensional-transaction-data
   python3 -m venv .venv
   source .venv/bin/activate
   ```
2. Install the app's packages and start it:
   ```bash
   pip install -r fraud-system/app/requirements.txt
   streamlit run fraud-system/app/Home.py
   ```
3. Open the local URL Streamlit prints (usually http://localhost:8501), or use the hosted version at [banking1b.streamlit.app](https://banking1b.streamlit.app/). Deployment notes are in [fraud-system/README.md](fraud-system/README.md).

### Option B: reproduce the full pipeline

1. Install everything: `pip install -r requirements.txt`.
2. Accept the [IEEE-CIS competition rules](https://www.kaggle.com/competitions/ieee-fraud-detection) on Kaggle. Then download the data with [import_kaggle_data.ipynb](notebooks/import_kaggle_data.ipynb) or `bash scripts/download_data.sh`. Credentials come from environment variables, a `.env` file (copy [.env.example](.env.example)) or `~/.kaggle/kaggle.json`. Never commit credentials.
3. Run the notebooks in order:
   1. [BTT_Mastercard_EDA_Combined.ipynb](notebooks/BTT_Mastercard_EDA_Combined.ipynb): exploratory analysis.
   2. [BTT_Mastercard_Feature_Engineering_Final.ipynb](notebooks/BTT_Mastercard_Feature_Engineering_Final.ipynb): writes the feature tables to `outputs/feature_engineering/fe_final_v1/`.
   3. [BTT_Mastercard_Baseline_Models_Combined.ipynb](notebooks/BTT_Mastercard_Baseline_Models_Combined.ipynb): baselines and neural networks (validation only).
4. Train and freeze the final models. The two scripts run in separate processes because PyTorch and LightGBM can deadlock together on macOS.
   ```bash
   python fraud-system/model/train_trees.py   # LightGBM tuning + freeze, comparison models, one holdout scoring (~1 h)
   python fraud-system/model/train_nets.py    # neural networks (~10 min)
   ```
5. Run [BTT_Mastercard_Final_Evaluation.ipynb](notebooks/BTT_Mastercard_Final_Evaluation.ipynb). It writes the report figures and rebuilds the demo bundle.
6. Optional, to rebuild the slides (needs only the demo bundle): run `python markdowns/latex/coach_metrics.py` for the extra metrics and the confusion-matrix figure. Then compile [Banking1B_Final_Presentation.tex](markdowns/latex/Banking1B_Final_Presentation.tex), and run `python markdowns/latex/make_pptx.py` for the editable PowerPoint.

The full pipeline needs several GB of RAM. Raw data, feature tables and intermediate predictions are ignored by Git.

---

## 🏗️ **Project Overview**

**Objective.** Build a binary classifier that ranks online payments by fraud risk, and find out whether a transaction's **temporal and behavioral context** improves detection over treating each transaction on its own.

**Scope.** We used the public IEEE-CIS Fraud Detection data and covered the full path from raw data to a working prototype: EDA, leakage-safe feature engineering, conventional and deep-learning models, a single untouched holdout evaluation, explanations, and a demo app. Real-time streaming, production deployment and Kaggle's unlabeled test set were out of scope.

**Goals.** The brief set seven success criteria. Each one maps to a part of this repository:

| Criterion | Where |
|---|---|
| Reproducible data-processing and modeling pipeline | Notebooks 1–4 and the `fraud-system/model/` scripts |
| Strong conventional baseline | Logistic regression, XGBoost, LightGBM (combined baseline notebook) |
| A deep-learning model on a chronological split | MLPs with categorical embeddings (baseline notebook; `train_nets.py`) |
| Evidence on whether temporal context helps | History ablation with time-block bootstrap (final evaluation, Section 6) |
| Interpretable risk output | TreeSHAP per transaction and globally (Section 10; demo) |
| Prototype that scores sample transactions | [Streamlit app](fraud-system/) |
| Documented limitations, leakage risks, deployment considerations | [Final report](markdowns/Banking1B_Final_Report.pdf), Section 11 |

**Motivation and business relevance.** Card-not-present fraud is one of the largest sources of payment losses. Each missed fraud costs the issuer or merchant the payment plus chargeback fees. Each false alarm delays or declines a good customer's payment, which costs sales and trust. Fraud teams can only review a small share of traffic, so the useful question is not "is this payment fraud?" but "**which payments should analysts look at first, and how much fraud does a fixed review budget catch?**" That is why we judge models on average precision (AP), recall at a fixed review rate or false-positive rate, and legitimate alerts per fraud caught, rather than accuracy. Predicting "legitimate" for every payment is already 96.5% accurate. The prototype gives analysts a ranked score, a risk band and the top reasons behind each score.

---

## 📊 **Data Exploration**

### Dataset

| | |
|---|---|
| **Source** | [IEEE-CIS Fraud Detection](https://www.kaggle.com/competitions/ieee-fraud-detection) (Vesta Corporation e-commerce payments, via Kaggle) |
| **Size** | 590,540 labeled training transactions (20,663 fraud, 3.5%); 506,691 unlabeled test transactions |
| **Structure** | A transaction table (394 columns) and an identity table (41 columns), joined on `TransactionID` into 434 columns. Identity data exists for about 24% of transactions. |
| **Feature groups** | `TransactionAmt`, `ProductCD`, `card1–6`, `addr1–2`, email domains, `dist1–2`; anonymized `C1–14` (counts), `D1–15` (time deltas), `M1–9` (match checks), `V1–339` (Vesta-engineered); identity `id_01–38`, `DeviceType`, `DeviceInfo` |
| **Time** | `TransactionDT` is a relative offset in seconds covering about 182 days |
| **Label** | `isFraud`. Kaggle's test labels are not public, so all evaluation uses the labeled data. |

### Preprocessing, cleaning and assumptions

- **Join and types.** We left-joined identity onto transactions, renamed the test set's `id-01` columns to `id_01`, and downcast floats to `float32` to fit in memory (keeping `TransactionAmt` as `float64`).
- **Chronological split, not random.** Rows are sorted by time and split 80/10/10: train 472,432, validation 59,054, holdout 59,054. Each boundary moves to the start of a timestamp, so payments made in the same second never land in two periods. A random split would leak future account behavior into training.
- **Missing values kept, not imputed, for trees.** 414 of 434 columns have gaps, and the gaps carry signal (see below). Tree models see `NaN` directly. The neural-net table imputes and scales using training statistics only, with explicit missing flags.
- **Training-only statistics.** Every encoding, median, frequency and cluster is learned on the training period and applied unchanged to later periods. Account-history features use only strictly earlier transactions.
- **Approximate account IDs.** The data has no customer ID. We built two account keys from card, address, email and the estimated card start date (`day − D1`), and we treat them as approximations.
- **Redundant columns.** Within each missingness block, V columns with |Spearman ρ| > 0.95 to a kept column are dropped from the neural-net table (339 → 210). Trees keep all of them.
- **Leakage checks.** An automated check rejects `isFraud`, `TransactionID` and `TransactionDT` as features, and the feature notebook ends with alignment and leakage tests.

### Key EDA insights

From the [combined EDA notebook](notebooks/BTT_Mastercard_EDA_Combined.ipynb), training period only:

| Finding | Evidence | What we did |
|---|---|---|
| Fraud is rare and drifts | 3.51% of training transactions; 2.39% in days 1–25 vs 3.88% after | Chronological split; judge models on later data |
| Product mix matters | Product C is 12% of transactions but 38% of fraud | Product-relative amount features; per-product results |
| Missingness carries signal | 414 of 434 columns have gaps, in 24 blocks; `D7` present → 15.0% fraud vs 2.7% when missing | Missingness-block flags, counts and clusters |
| Missing addresses hide risk | 11.4% of rows but 36.9% of fraud | A second account key that does not need an address |
| Fraud clusters by account | Among repeat approximate accounts, 89% of fraud sits in accounts that are at least half fraud | Account-history and velocity features; the history ablation |

<p align="center"><img src="docs/figures/eda_product_share.png" width="680" alt="Share of transactions vs share of fraud by product"></p>

**Figure 1. Product C punches far above its weight.** It is 12% of transactions but 38% of fraud (11.3% fraud rate). Product W is 73% of traffic with a low 2.1% rate, yet still holds the most fraud (43%) because of its volume. This is why we report results by product. W later proved the hardest segment.

<p align="center"><img src="docs/figures/eda_product_drift.png" width="680" alt="Fraud rate within each product, days 1-25 vs after day 25"></p>

**Figure 2. Fraud rates drift over time, within products.** From the first 25 days to the rest of the training period, fraud within product H rose from 1.7% to 10.3% and within R from 0.9% to 7.4%. The drift comes from changes inside products, not only a shifting product mix. A random split would hide this, so we split by time and tested on the latest data.

<p align="center"><img src="docs/figures/eda_missing_per_txn.png" width="900" alt="Number of missing values per transaction, fraud vs legitimate"></p>

**Figure 3. Fraud transactions are more complete.** The median fraud is missing 139 of 434 values; the median legitimate payment is missing 212. Fraud forms clusters near 90 and 130 missing values, so *which* data sources are present is itself a signal. We kept missing values as-is for trees and added block flags, counts and clusters.

More detail: [EDA summary notes](markdowns/EDA_Summary_Notes_1.md) and [EDA presentation](markdowns/BTT-Presentation-EDA.pptx).

---

## 🧠 **Model Development**

### Why these methods and tools

| Choice | Reason |
|---|---|
| **Gradient-boosted trees (LightGBM, XGBoost)** | The standard for large tabular data. They handle missing values natively (important here), mixed scales and feature interactions, and train in minutes on 470k × 537. LightGBM also has native categorical support and exact, fast TreeSHAP. |
| **Neural network with categorical embeddings** | The brief asked for a deep-learning model. Embeddings learn a vector for each card, address and email ID: the deep-learning way to represent high-cardinality IDs. |
| **Logistic regression** | A transparent linear baseline that shows how much the non-linear models add. |
| **No sequence model (RNN / Transformer)** | We first tested whether account history helps at all, using explicit history features. It did not add lift (see Results), so a sequence model was unlikely to pay off in the time available. It stays a next step. |
| **Average precision as the main metric** | With 3.5% fraud, accuracy and ROC-AUC look good even for weak models. AP measures how well fraud is ranked at the top of the list, which is what a review team uses. |
| **Optuna** | Efficient search over LightGBM settings within a small, fixed budget (20 trials). |
| **SHAP** | Per-transaction reasons an analyst can act on, plus global feature importance. |
| **Streamlit** | A shareable web prototype in pure Python, deployable for free on Streamlit Community Cloud. |

### Technical approach

```
raw CSVs ──► join + time split ──► feature engineering ──► model training ──► freeze ──► holdout (once) ──► SHAP + demo
            (80/10/10 by time)    (train-only statistics)  (early stopping     (model,
                                   tree table: 537 cols     and selection on    threshold)
                                   NN table: 515 cols       validation)
```

**Features.** The [feature-engineering notebook](notebooks/BTT_Mastercard_Feature_Engineering_Final.ipynb) builds 107 features, all from training-period statistics or strictly earlier transactions:
- Account history and velocity for two approximate account keys (48)
- Missingness flags, counts and clusters (29)
- Frequency encodings (14)
- Amount, time and device features (13)
- Out-of-time target encodings (3)

It writes a 537-column tree table and a 515-column neural-net table. Details: [feature engineering explained](markdowns/Feature_Engineering_Explained.md).

**Training process.**
1. **Baselines.** We trained every model family on the training period and compared them on validation with one shared `evaluate()` function. Early stopping (100 rounds, on validation AP) sets the number of trees.
2. **Tuning.** A 20-trial Optuna search over LightGBM settings at learning rate 0.1, then the best settings retrained at 0.05 on three seeds. A rule fixed in advance adopted the tuned settings only if they beat the team settings on all three paired seeds (they did).
3. **Neural networks.** A 256–128 MLP with BatchNorm, ReLU and 20% dropout. It has learned embeddings (up to 16 dimensions) for card, address, email and other ID columns, trained with Adam and early stopping on three seeds. Weighting fraud rows 5.24× was tested and dropped (no measurable gain).
4. **Freeze.** The chosen model and its alert threshold (the score at which 5% of validation is flagged) were saved before the holdout was loaded.
5. **Holdout.** Every frozen model scored the last 59,054 transactions once. Nothing was re-chosen afterwards.

**Validation results** (all scored by the same `evaluate()`):

| Model | Validation AP | Notes |
|---|---:|---|
| Logistic regression | 0.427 | Two independent pipelines reach the same ceiling |
| MLP 256–128 | 0.515 ± 0.005 | Hidden layers beat a linear model on the same inputs |
| MLP + categorical embeddings (+ fraud weighting) | 0.564 ± 0.003 | Embeddings are the largest gain; weighting adds nothing measurable |
| XGBoost (integer-coded categories) | 0.613 | |
| LightGBM, team settings | 0.638 ± 0.006 | |
| **LightGBM, tuned (final)** | **0.655 ± 0.002** | Beat team settings on 3/3 seeds |

Blending LightGBM with XGBoost or the network never helped on validation.

---

## 🔑 **Code Highlights**

| File / function | What it does |
|---|---|
| [fraud-system/model/common.py](fraud-system/model/common.py) | Shared paths, feature-set loading and the leakage guard. **`evaluate(y, score, amount)`** returns every metric (AP, ROC-AUC, KS, recall at 0.1/0.5/1% FPR, legitimate alerts per fraud at 50–90% detection, fraud cases and dollars in the riskiest 1–20%), so every model is judged the same way. `ranked_operating_points()` computes the full threshold table. |
| [fraud-system/model/train_trees.py](fraud-system/model/train_trees.py) | `fit_lgbm()` trains LightGBM with early stopping and caches results. The script runs the Optuna search, applies the adoption rule, freezes the model to `artifacts/lightgbm_final.txt`, trains the comparison models (XGBoost, logistic regression, LightGBM without history) and scores the holdout once. |
| [fraud-system/model/train_nets.py](fraud-system/model/train_nets.py) | `TabularMLP` (MLP + embeddings), `train()` with early stopping, and the rule fixed in advance for which network scores the holdout. |
| [fraud-system/model/build_demo_bundle.py](fraud-system/model/build_demo_bundle.py) | Writes the small demo bundle the app reads: frozen thresholds, segment and weekly AP, global SHAP, PR curves, and 3,000 holdout transactions. |
| [fraud-system/app/core.py](fraud-system/app/core.py) | App helpers: `load_model()`, `risk_band()`, `explain()` (TreeSHAP top reasons for one transaction) and `describe()` (plain-English feature names). |
| [fraud-system/app/Home.py](fraud-system/app/Home.py), [pages/](fraud-system/app/pages/) | The Streamlit pages: Home, Score a transaction, Review queue, Model performance. |
| [notebooks/BTT_Mastercard_Final_Evaluation.ipynb](notebooks/BTT_Mastercard_Final_Evaluation.ipynb) | Holdout analysis: model comparison, history ablation with a time-block bootstrap, segments, weekly stability, calibration, error analysis and SHAP. |
| [markdowns/latex/coach_metrics.py](markdowns/latex/coach_metrics.py) | F1, precision, FPR/FNR and the confusion matrix from the committed demo bundle. |

---

## 📈 **Results & Key Findings**

**Holdout: 59,054 later transactions, 3.75% fraud, scored once.**

| Model | AP | ROC-AUC | Recall @1% FPR | Recall (riskiest 5%) | Precision | F1 | FPR | FNR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **LightGBM (final)** | **0.589** | **0.918** | **51.5%** | **61.5%** | **46.1%** | **0.53** | **2.8%** | **38.5%** |
| XGBoost | 0.568 | 0.915 | 47.7% | 59.4% | 44.5% | 0.51 | 2.9% | 40.6% |
| Neural net + embeddings | 0.519 | 0.897 | 43.0% | 57.0% | 42.7% | 0.49 | 3.0% | 43.0% |
| Logistic regression (baseline) | 0.472 | 0.883 | 37.1% | 51.2% | 38.4% | 0.44 | 3.2% | 48.8% |
| *Random ranking* | *0.038* | *0.500* | *1.0%* | *5.0%* | *3.8%* | | | |

Recall, precision, F1, FPR and FNR use the same budget for every model: the riskiest 5% of holdout payments (2,953) flagged. LightGBM improves AP by **25% over the logistic-regression baseline** and leads on every metric. Computed by [coach_metrics.py](markdowns/latex/coach_metrics.py) ([coach_metrics.json](markdowns/latex/coach_metrics.json)).

<p align="center">
  <img src="markdowns/latex/slide_figs/fig_pr_holdout.png" width="520" alt="Precision-recall curves on the holdout">
  <img src="markdowns/latex/slide_figs/fig_confusion.png" width="430" alt="Confusion matrix at the frozen threshold">
</p>

**Figure 4.** *Left:* precision-recall curves on the holdout. LightGBM stays on top through the 30–70% recall range, where a review team operates. *Right:* the confusion matrix at the alert threshold frozen on validation.

- **Workload.** The frozen threshold flagged 6.1% of holdout payments (about 171 alerts per day). It caught **65.4% of fraud (1,447 of 2,213)** and **60.3% of fraud dollars** at 40% precision, so **1.5 legitimate alerts per fraud caught** (F1 0.50, FPR 3.8%, FNR 34.6%). Catching 90% of fraud would cost 8 legitimate alerts per fraud.
- **Segments.** Strong on products C and R (AP 0.75, 0.84) and on accounts seen in training (0.75). Weak on product W (0.35), transactions without identity data (0.36) and new accounts (0.39).
- **Stability.** No decay across holdout weeks. The model ranks well but under-estimates the later fraud rate (mean score 0.019 vs 0.0375), so scores should be used as a ranking or recalibrated.

<p align="center">
  <img src="markdowns/latex/slide_figs/fig_history_ablation.png" width="470" alt="Average precision with and without account-history features">
  <img src="markdowns/latex/slide_figs/fig_shap_family.png" width="440" alt="Share of SHAP attribution by feature family">
</p>

**Figure 5.** *Left:* the temporal-context test. Removing all 48 account-history features changes holdout AP by −0.0004 (95% CI −0.007 to +0.007). The other engineered features add +0.010 over raw columns (CI +0.002 to +0.018). *Right:* SHAP attribution by feature family. Anonymized `V` (21%) and `C` (15%) features carry the most, followed by card/address/email/amount (12%) and account history (10%). History is used, but it duplicates what the raw columns already carry.

Full analysis: [final evaluation notebook](notebooks/BTT_Mastercard_Final_Evaluation.ipynb) and [final report](markdowns/Banking1B_Final_Report.pdf).

---

## 💬 **Discussion and Reflection**

**What worked**
- **A strict evaluation protocol.** The time split, decisions made only on validation, and a single holdout look gave honest numbers. The validation-to-holdout drop (0.655 → 0.589) is real drift we can report, not something we tuned away.
- **Gradient-boosted trees on the full feature set.** LightGBM handled 537 sparse, partly missing features best and gave exact SHAP explanations cheaply. Tuning added a small but consistent gain (+0.017 AP on 3/3 seeds).
- **Keeping missing values as signal.** The EDA showed fraud and legitimate payments have different missingness patterns, and the trees used them directly.
- **Embeddings for the neural network.** Learned ID vectors were the largest single gain for the network (+0.05 validation AP).

**What did not work, and why**
- **Explicit account history added no lift.** The anonymized `C` (counts) and `D` (time deltas) columns are already Vesta's own account-history aggregates, so our features mostly repeat them. Temporal context matters, but this dataset already includes it.
- **The neural network trailed the trees.** On tabular data with many missing values and no strong sequence structure, trees usually win. The network was also less stable across seeds and harder to explain.
- **Blending and fraud weighting did not help.** The models made largely the same mistakes: 30% of fraud is missed by both LightGBM and the network.
- **Product W without identity data stayed hard.** 65% of missed fraud is product-W payments without device or identity data. For these the model sees little beyond card and amount. The limit is missing information, not model choice.
- **Scores are not calibrated probabilities after drift.** The fraud rate rose in the later period, so scores need recalibration before being read as probabilities.

**What we learned.** In fraud detection, accuracy is misleading. AP, false-alarm rates and analyst workload have to be read together. Testing a hypothesis cheaply (history features plus an ablation) before building a complex model (a sequence network) saved time and answered the research question directly.

---

## 🖥️ **Demo**

**Live: [https://banking1b.streamlit.app/](https://banking1b.streamlit.app/)** · code in [fraud-system/](fraud-system/)

The Streamlit app has four pages:
- **Home:** headline results.
- **Score a transaction:** a live score, risk band and top SHAP reasons for a real holdout payment.
- **Review queue:** move the review-budget slider to see alerts per day, fraud caught, precision and fraud dollars.
- **Model performance:** model comparison, PR curves, weekly stability, segments and global SHAP.

It uses Break Through Tech colors and runs from the committed model file.

---

## 🚀 **Next Steps**

- Add information for the hardest group, first-time product-W payments without device data: device and network signals, merchant or item data, and links between accounts through shared emails or devices.
- Try a separate model or threshold for product W.
- Recalibrate scores on recent labeled data and monitor drift, alert volume and precision.
- Evaluate on genuinely new accounts as the primary target, given the dataset's account-level labeling.
- Test sequence models (GRU, Transformer) over account histories, weighed against the history ablation result.
- For deployment: streaming feature computation, retraining on analyst-confirmed labels, and a threshold set with the fraud team's real capacity.

---

## 📝 **License**

A project license has not yet been selected. The team will confirm the license with the Challenge Advisor. Dataset access and use are governed separately by the Kaggle competition terms.

---

## 📄 **References**

- [IEEE-CIS Fraud Detection dataset and competition](https://www.kaggle.com/competitions/ieee-fraud-detection).
- [Challenge Overview](Challenge-Project-Overview.md) and [project plan](markdowns/plan.md).
- [EDA summary notes](markdowns/EDA_Summary_Notes_1.md), [EDA presentation](markdowns/BTT-Presentation-EDA.pptx).
- [Feature engineering explanation](markdowns/Feature_Engineering_Explained.md), [summary report](markdowns/BTT_Mastercard_Feature_Engineering_Summary.pdf), [presentation](<markdowns/Feature Engineering-Better-Explanation.pptx>).
- [Baseline models explained](markdowns/BTT_Mastercard_Baseline_Models_Explained.pdf), [small neural nets explained](markdowns/BTT_Mastercard_Small_Neural_Nets_Explained.pdf), [November progress update](markdowns/Banking1B_Progress_Update_Nov2026_Full.pdf).
- Ke et al., *LightGBM* (NeurIPS 2017); Chen & Guestrin, *XGBoost* (KDD 2016); Lundberg & Lee, *SHAP* (NeurIPS 2017); Akiba et al., *Optuna* (KDD 2019).

---

## 🙏 **Acknowledgements**

Thank you to Challenge Advisor **Debasmita Das**, AI Studio Coach **Harshini Donepudi**, and **Break Through Tech AI Studio** for guidance and support. We also acknowledge IEEE-CIS, Vesta, and Kaggle for making the competition data available.
