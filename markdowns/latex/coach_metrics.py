"""Extra holdout metrics requested in coach feedback (F1, false-positive / false-negative rates, confusion matrix).

Run from the repo root:  python markdowns/latex/coach_metrics.py
Needs only the demo bundle (fraud-system/app/demo), not the raw Kaggle data.

Two operating points, both on the 59,054-payment holdout:
  * Same 5% review budget for every model (the riskiest 2,953 payments). Derived exactly from the
    `holdout_fraud_cases_top5pct` numbers in results.json, which come from the shared evaluate().
  * The final LightGBM at its frozen alert threshold (chosen on validation), computed from holdout_scores.parquet.
Writes slide_figs/fig_confusion.png and coach_metrics.json next to this script.
"""
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from matplotlib import font_manager as fm

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
DEMO = HERE.parents[1] / "fraud-system" / "app" / "demo"
R = json.loads((DEMO / "results.json").read_text())
H = pd.read_parquet(DEMO / "holdout_scores.parquet")

NAMES = {"lgbm_final": "LightGBM (final)", "xgb_codes": "XGBoost", "net": "Neural net + embeddings", "logreg": "Logistic regression"}


def rates(tp, fp, fn, tn):
    p = tp / (tp + fp); r = tp / (tp + fn)
    return {"tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn), "precision": p, "recall": r,
            "f1": 2 * p * r / (p + r), "fpr": fp / (fp + tn), "fnr": fn / (fn + tp), "flagged": int(tp + fp)}


y = H.is_fraud.to_numpy(); n, pos = len(y), int(y.sum()); neg = n - pos
top_n = max(1, int(round(n * 0.05)))  # same rule as common.evaluate()

out = {"holdout_rows": n, "holdout_fraud": pos, "budget_5pct": {}, "frozen_threshold": {}}
for row in R["comparison"]:
    if row["model"] not in NAMES:
        continue
    tp = int(round(row["holdout_fraud_cases_top5pct"] * pos)); fp = top_n - tp
    out["budget_5pct"][row["model"]] = {**rates(tp, fp, pos - tp, neg - fp), "ap": row["holdout_pr_auc"],
                                        "roc_auc": row["holdout_roc_auc"], "recall_at_1pct_fpr": row["holdout_recall_at_1pct_fpr"]}

# Sanity check: recompute LightGBM's 5% budget from the per-row scores
order = np.argsort(-H.score.to_numpy(), kind="stable")
assert int(y[order][:top_n].sum()) == out["budget_5pct"]["lgbm_final"]["tp"]

thr = R["thresholds"]["review"]
flag = H.score.to_numpy() >= thr
tp, fp = int((flag & (y == 1)).sum()), int((flag & (y == 0)).sum())
cm = rates(tp, fp, pos - tp, neg - fp)
amt = H.amount.to_numpy()
cm.update(threshold=thr, fraud_dollars_missed=float(amt[(~flag) & (y == 1)].sum()),
          fraud_dollars_total=float(amt[y == 1].sum()), legit_per_fraud=fp / tp)
assert abs(cm["recall"] - R["holdout_at_threshold"]["recall"]) < 1e-9
out["frozen_threshold"]["lgbm_final"] = cm
(HERE / "coach_metrics.json").write_text(json.dumps(out, indent=1))

for k, v in out["budget_5pct"].items():
    print(f"{NAMES[k]:26s} AP {v['ap']:.3f}  ROC {v['roc_auc']:.3f}  F1 {v['f1']:.3f}  P {v['precision']:.3f}  "
          f"R {v['recall']:.3f}  FPR {v['fpr']:.2%}  FNR {v['fnr']:.2%}  TP {v['tp']} FP {v['fp']}")
print("frozen threshold:", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in cm.items()})

# ------------------------------------------------------------------ confusion matrix figure
# The bundled TTFs carry a wrong family name ("Montserrat Thin"), so load each weight by file path.
FONT = {w: str(HERE / "brand" / "fonts" / f"Montserrat-{w}.ttf") for w in (400, 700)}


def f(size, bold=False):
    return fm.FontProperties(fname=FONT[700 if bold else 400], size=size)


NAVY, RED, PANEL, INK, MUTED = "#002D45", "#B3261E", "#F1F4F6", "#1F3A4D", "#5F7383"
plt.rcParams.update({"text.color": INK, "savefig.dpi": 220})

fig, ax = plt.subplots(figsize=(6.4, 4.6))
cells = [  # (row, col, count, label, fill, text colour)
    (0, 0, cm["tn"], "Correctly passed", PANEL, INK),
    (0, 1, cm["fp"], "False alarms (FP)", "#F6E3C5", INK),
    (1, 0, cm["fn"], "Missed fraud (FN)", "#F3D3D0", RED),
    (1, 1, cm["tp"], "Fraud caught (TP)", "#D6ECDA", NAVY)]
share = {(0, 0): cm["tn"] / neg, (0, 1): cm["fpr"], (1, 0): cm["fnr"], (1, 1): cm["recall"]}
for r, c, cnt, lab, fill, tc in cells:
    x, yy = c + 0.49, 1 - r
    ax.add_patch(plt.Rectangle((c, yy), 0.98, 0.98, color=fill))
    ax.text(x, yy + 0.62, f"{cnt:,}", ha="center", va="center", fontproperties=f(24, True), color=tc)
    ax.text(x, yy + 0.36, lab, ha="center", va="center", fontproperties=f(11), color=tc)
    ax.text(x, yy + 0.18, f"{share[(r, c)]:.1%} of {'legit' if r == 0 else 'fraud'}", ha="center", va="center",
            fontproperties=f(10), color=MUTED)
ax.set_xlim(-0.02, 2); ax.set_ylim(-0.02, 2); ax.set_aspect("equal"); ax.axis("off")
for c, lab in enumerate(["Not flagged", "Flagged for review"]):
    ax.text(c + 0.49, 2.06, lab, ha="center", va="bottom", fontproperties=f(12, True), color=NAVY)
for r, lab in enumerate(["Legitimate", "Fraud"]):
    ax.text(-0.06, 1 - r + 0.49, f"{lab}\n({[neg, pos][r]:,})", ha="right", va="center", fontproperties=f(12, True), color=NAVY)
fig.subplots_adjust(left=0.2, right=0.98, top=0.9, bottom=0.02)
fig.savefig(HERE / "slide_figs" / "fig_confusion.png", facecolor="white")
print("wrote slide_figs/fig_confusion.png")
