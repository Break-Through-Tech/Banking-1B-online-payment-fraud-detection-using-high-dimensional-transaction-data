# Online Payment Fraud Detection Using High-Dimensional Transaction Data

Banking 1B · Break Through Tech AI Studio · Fall 2026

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

- Built a **leakage-safe pipeline** on 590,540 labeled IEEE-CIS transactions: chronological 80/10/10 split, all choices made on validation, and a **final holdout scored exactly once**.
- Final model **LightGBM (tuned, 537 features): holdout average precision 0.589** (random = 0.038), ROC-AUC 0.918.
- At an alert threshold frozen on validation (review the riskiest 5%), it caught **65% of fraud cases and 60% of fraud dollars**, with **1.5 legitimate alerts per fraud caught** (F1 0.50, false-positive rate 3.8%).
- Compared fairly against **XGBoost (0.568)**, a **neural network with categorical embeddings (0.518 ± 0.003)** and **logistic regression (0.472)** on the same holdout rows.
- Showed that **explicit account-history features add no measurable lift** (ΔAP −0.000, 95% CI −0.007 to 0.007): the raw count and time-delta columns already encode account history.
- **SHAP explanations** for every score, and a **Streamlit prototype** that scores real holdout transactions live.

---

## 👩🏽‍💻 **Setup and Installation**

```bash
git clone https://github.com/Break-Through-Tech/Banking-1B-online-payment-fraud-detection-using-high-dimensional-transaction-data.git
cd Banking-1B-online-payment-fraud-detection-using-high-dimensional-transaction-data
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

**Run the demo only** (no dataset needed; the frozen model and a 3,000-transaction demo sample are committed):

```bash
pip install -r fraud-system/app/requirements.txt
streamlit run fraud-system/app/Home.py
```

The hosted version is at [https://banking1b.streamlit.app/](https://banking1b.streamlit.app/); deployment notes are in [fraud-system/README.md](fraud-system/README.md).

**Reproduce everything.** Accept the IEEE-CIS competition rules on Kaggle, then download the data with [import_kaggle_data.ipynb](notebooks/import_kaggle_data.ipynb) (credentials from environment variables, `.env` — copy [.env.example](.env.example) — or `~/.kaggle/kaggle.json`) or with `bash scripts/download_data.sh`. Then run, in order:

1. [BTT_Mastercard_EDA_Combined.ipynb](notebooks/BTT_Mastercard_EDA_Combined.ipynb) — exploratory analysis
2. [BTT_Mastercard_Feature_Engineering_Final.ipynb](notebooks/BTT_Mastercard_Feature_Engineering_Final.ipynb) — writes the feature tables to `outputs/feature_engineering/fe_final_v1/`
3. [BTT_Mastercard_Baseline_Models_Combined.ipynb](notebooks/BTT_Mastercard_Baseline_Models_Combined.ipynb) — baselines and neural networks (validation only)
4. Final stage (training scripts, then the analysis notebook):
   ```bash
   python fraud-system/model/train_trees.py   # LightGBM tuning + freeze, comparison models, one holdout scoring (~1 h)
   python fraud-system/model/train_nets.py    # neural networks (separate process; ~10 min)
   ```
   then run [BTT_Mastercard_Final_Evaluation.ipynb](notebooks/BTT_Mastercard_Final_Evaluation.ipynb), which writes the report figures and rebuilds the demo bundle.

**Rebuild the slides** (needs only the demo bundle): `python markdowns/latex/coach_metrics.py` (extra metrics and confusion-matrix figure), then compile [Banking1B_Final_Presentation.tex](markdowns/latex/Banking1B_Final_Presentation.tex) and run `python markdowns/latex/make_pptx.py` for the editable PowerPoint.

The full pipeline needs several GB of RAM. Raw data, feature tables and intermediate predictions are ignored by Git. Never commit credentials.

---

## 🏗️ **Project Overview**

This Break Through Tech AI Studio challenge project asked whether transaction history and behavioral context improve online payment fraud detection, and at what cost in false alerts and analyst workload. Fraud detection is a ranking problem under heavy class imbalance (3.5% fraud) and drift: a model must rank tomorrow's fraud above tomorrow's legitimate payments, and a fraud team can only review a small share of transactions.

The project brief's seven success criteria and where each is met:

| Criterion | Where |
|---|---|
| Reproducible data-processing and modeling pipeline | Notebooks 1–4 and `fraud-system/model/` scripts |
| Strong conventional baseline | Logistic regression, XGBoost, LightGBM (combined baseline notebook) |
| A deep-learning model on a chronological split | MLPs with categorical embeddings (Eric's sections of the baseline notebook; final follow-up) |
| Evidence on whether temporal context helps | History ablation with time-block bootstrap (final evaluation, Section 6) |
| Interpretable risk output | TreeSHAP per transaction and globally (Section 10; demo) |
| Prototype that scores sample transactions | [Streamlit app](fraud-system/) |
| Documented limitations, leakage risks, deployment considerations | [Final report](markdowns/Banking1B_Final_Report.pdf), Section 11 |

---

## 📊 **Data Exploration**

The IEEE-CIS Fraud Detection dataset (Vesta, via Kaggle) contains 590,540 labeled training transactions and 506,691 unlabeled test transactions. Transaction and identity tables are joined on `TransactionID` (434 columns); identity data exists for about a quarter of transactions, and most features are anonymized (`C`, `D`, `M`, `V`, `id_*`). Time is a relative offset covering about 182 days. Kaggle test labels are not public, so all evaluation uses the labeled data.

Key findings from the [combined EDA](notebooks/BTT_Mastercard_EDA_Combined.ipynb) (training period only):

| Finding | Evidence |
|---|---|
| Fraud is rare and drifts | 3.51% of training transactions; 2.39% in days 1–25 vs 3.88% after, mostly from changes within products |
| Product mix matters | Product C has an 11.3% fraud rate; low-rate product W is 73% of transactions and holds the most fraud |
| Missingness carries signal | 414 of 434 columns have gaps, in 24 blocks; e.g. `D7` present → 15.0% fraud vs 2.7% when missing |
| Missing addresses hide risk | 11.4% of rows but 36.9% of fraud, motivating a second account key |
| Fraud clusters by account | Among repeat approximate accounts (card + address + start day), 89% of fraud sits in accounts that are at least half fraud |

More detail: [EDA summary notes](markdowns/EDA_Summary_Notes_1.md) and [EDA presentation](markdowns/BTT-Presentation-EDA.pptx).

---

## 🧠 **Model Development**

**Features.** The [feature-engineering notebook](notebooks/BTT_Mastercard_Feature_Engineering_Final.ipynb) builds 107 engineered features, all from training-period statistics or strictly earlier transactions: account history and velocity for two approximate account keys (48), missingness flags and clusters (29), frequency encodings (14), amount/time/device features (13) and out-of-time target encodings (3). It writes a 537-column tree table and a 515-column neural-net table. Details: [feature engineering explained](markdowns/Feature_Engineering_Explained.md).

**Split.** Chronological: train = first 80% (472,432), validation = next 10% (59,054), holdout = last 10% (59,054). Validation chose early stopping, settings, the model and the threshold; the holdout was loaded only after everything was frozen.

**Models** (all scored by one shared `evaluate()` function):

| Model | Validation AP | Notes |
|---|---:|---|
| Logistic regression | 0.427 | Two independent pipelines reach the same ceiling |
| MLP 256–128 | 0.515 ± 0.005 | Hidden layers beat a linear model on the same inputs |
| MLP + categorical embeddings (+ fraud weighting) | 0.564 ± 0.003 | Embeddings are the largest gain; weighting adds nothing measurable |
| XGBoost (integer-coded categories) | 0.613 | |
| LightGBM, team settings | 0.638 ± 0.006 | |
| **LightGBM, tuned (final)** | **0.655 ± 0.002** | 20-trial Optuna search; beat team settings on 3/3 seeds |

Blending LightGBM with XGBoost or the network never helped. Metrics: average precision (primary), ROC-AUC, KS, recall at 1% FPR, legitimate alerts per fraud caught (TFPR) at 50–90% detection, and fraud cases/dollars captured in the riskiest 5%.

---

## 📈 **Results & Key Findings**

**Holdout (59,054 later transactions, 3.75% fraud, scored once):**

| Model | AP | ROC-AUC | Recall @1% FPR | Recall (riskiest 5%) | Precision | F1 | FPR | FNR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **LightGBM (final)** | **0.589** | **0.918** | **51.5%** | **61.5%** | **46.1%** | **0.53** | **2.8%** | **38.5%** |
| XGBoost | 0.568 | 0.915 | 47.7% | 59.4% | 44.5% | 0.51 | 2.9% | 40.6% |
| Neural net + embeddings | 0.519 | 0.897 | 43.0% | 57.0% | 42.7% | 0.49 | 3.0% | 43.0% |
| Logistic regression | 0.472 | 0.883 | 37.1% | 51.2% | 38.4% | 0.44 | 3.2% | 48.8% |

Recall, precision, F1, FPR and FNR are at the same budget for every model: the riskiest 5% of holdout payments (2,953) flagged. Computed by [coach_metrics.py](markdowns/latex/coach_metrics.py) from the committed demo bundle ([coach_metrics.json](markdowns/latex/coach_metrics.json)).

- **Workload:** the threshold frozen on validation flagged 6.1% of holdout payments (about 171 alerts per day), catching **65.4% of fraud (1,447 of 2,213)** and **60.3% of fraud dollars** at 40% precision (**1.5 legitimate alerts per fraud**). Confusion matrix at that threshold: 1,447 fraud caught, 766 missed, 2,157 false alarms, 54,684 correctly passed (F1 0.50, FPR 3.8%, FNR 34.6%; [figure](markdowns/latex/slide_figs/fig_confusion.png)). Catching 90% of fraud costs 8 legitimate alerts per fraud.
- **Temporal context:** removing all account-history features changes holdout AP by −0.0004 (95% CI −0.007 to +0.007). Other engineered features add +0.010 over raw columns (CI +0.002 to +0.018).
- **Segments:** strong on products C and R (AP 0.75, 0.84) and on accounts seen in training (0.75); weak on product W (0.35), transactions without identity data (0.36) and new accounts (0.39).
- **Stability:** no decay across holdout weeks. Scores rank well but under-estimate the later fraud rate (mean score 0.019 vs 0.0375), so they should be used as a ranking or recalibrated.
- **Misses:** 35% of fraud is missed at the threshold; 65% of misses are product-W payments without identity data, and 30% of fraud is missed by both LightGBM and the neural network, pointing to missing information rather than model choice.
- **Explanations:** anonymized `V` (21%) and `C` (15%) features carry the most SHAP attribution, followed by card/address/email/amount fields (12%) and account history (10%).

Full analysis: [final evaluation notebook](notebooks/BTT_Mastercard_Final_Evaluation.ipynb) and [final report](markdowns/Banking1B_Final_Report.pdf).

---

## 🖥️ **Demo**

**Live: [https://banking1b.streamlit.app/](https://banking1b.streamlit.app/)** · code in [fraud-system/](fraud-system/)

The Streamlit app has four pages: **Home** (headline results), **Score a transaction** (live score, risk band and top SHAP reasons for a real holdout payment), **Review queue** (slide the review budget and see alerts per day, fraud caught, precision and fraud dollars) and **Model performance** (model comparison, PR curves, weekly stability, segments, global SHAP). It uses Break Through Tech colors and runs from the committed model file.

---

## 🚀 **Next Steps**

- Add information for the hardest group, first-time product-W payments without device data (device/network signals, merchant or item data, links between accounts through shared emails or devices).
- Try a separate model or threshold for product W.
- Recalibrate scores on recent labeled data and monitor drift, alert volume and precision.
- Evaluate on genuinely new accounts as the primary target, given the dataset's account-level labeling.
- Test sequence models over account histories, weighed against the history ablation result.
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
