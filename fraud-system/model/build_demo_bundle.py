"""Build the small data bundle the Streamlit demo reads (fraud-system/app/demo/).

Run from the repo root after train_trees.py and train_nets.py:
    .venv/bin/python fraud-system/model/build_demo_bundle.py

Writes
  results.json            model comparison (validation + holdout), thresholds frozen on validation,
                          segment AP, weekly AP, global SHAP, PR curve points
  holdout_scores.parquet  final-model score, label, amount and product for every holdout transaction
  transactions.parquet    3,000 holdout transactions with model features, for live scoring in the app
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (APP_DATA_DIR, ARTIFACT_DIR, FE_DIR, OUT_DIR, REVIEW_BUDGET, evaluate,  # noqa: E402
                    feature_set, load, metadata, read_score)

TREE_DIR, NET_DIR = OUT_DIR / "trees", OUT_DIR / "nets"
APP_DATA_DIR.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(7)

tree_decision = json.loads((TREE_DIR / "decision.json").read_text())
net_decision = json.loads((NET_DIR / "decision.json").read_text())
final_name, net_name = tree_decision["chosen"], net_decision["chosen"]

# ----------------------------------------------------------------------------- validation + holdout scores
_, y_va = load("validation", "tree", ["TransactionAmt"])
X_va_amt = load("validation", "tree", ["TransactionAmt"])[0]["TransactionAmt"].to_numpy(float)
val_scores = {
    "lgbm_final": read_score(TREE_DIR / f"{final_name}__s0_val.parquet", y_va.index),
    "xgb_codes": read_score(TREE_DIR / "xgb_codes__s0_val.parquet", y_va.index),
    "net": read_score(NET_DIR / f"{net_name}__s0_val.parquet", y_va.index),
    "logreg": read_score(TREE_DIR / "logreg__s0_val.parquet", y_va.index),
    "lgbm_no_history": read_score(TREE_DIR / "lgbm_no_history__s0_val.parquet", y_va.index),
    "lgbm_raw": read_score(TREE_DIR / "lgbm_raw__s0_val.parquet", y_va.index),
}
ho = pd.read_parquet(TREE_DIR / "holdout_predictions.parquet")
net_ho = pd.read_parquet(NET_DIR / "holdout_predictions.parquet")
assert np.array_equal(ho.row_index.to_numpy(), net_ho.row_index.to_numpy())
ho_scores = {"lgbm_final": ho[f"score_{final_name}"].to_numpy(), "xgb_codes": ho.score_xgb_codes.to_numpy(),
             "net": net_ho.score_s0.to_numpy(), "logreg": ho.score_logreg.to_numpy(),
             "lgbm_no_history": ho.score_lgbm_no_history.to_numpy(), "lgbm_raw": ho.score_lgbm_raw.to_numpy()}
y_ho, amt_ho = ho.y.to_numpy(), ho.amount.to_numpy()

KEEP = ["pr_auc", "roc_auc", "ks", "recall_at_1pct_fpr", "tfpr_at_50pct_detection", "tfpr_at_80pct_detection",
        "tfpr_at_90pct_detection", "fraud_cases_top5pct", "fraud_dollars_top5pct", "fraud_rate"]
comparison = []
for k in val_scores:
    v, h = evaluate(y_va, val_scores[k], X_va_amt), evaluate(y_ho, ho_scores[k], amt_ho)
    comparison.append({"model": k, **{f"val_{m}": v[m] for m in KEEP}, **{f"holdout_{m}": h[m] for m in KEEP}})
net_seed_ap = [float(average_precision_score(y_ho, net_ho[f"score_s{s}"])) for s in (0, 1, 2)]

# ----------------------------------------------------------------------------- thresholds frozen on validation
s_va = val_scores["lgbm_final"]
thresholds = {"review": float(np.quantile(s_va, 1 - REVIEW_BUDGET)), "high": float(np.quantile(s_va, 0.99)),
              "review_budget": REVIEW_BUDGET, "chosen_on": "validation"}
s_ho = ho_scores["lgbm_final"]
flag = s_ho >= thresholds["review"]
at_threshold = {"review_rate": float(flag.mean()), "recall": float(y_ho[flag].sum() / y_ho.sum()),
                "precision": float(y_ho[flag].mean()),
                "legit_per_fraud": float((~y_ho.astype(bool) & flag).sum() / max(1, (y_ho.astype(bool) & flag).sum())),
                "fraud_dollars": float(amt_ho[flag & (y_ho == 1)].sum() / amt_ho[y_ho == 1].sum())}

# ----------------------------------------------------------------------------- segments + weekly stability
ALL = feature_set("all")
X_ho, _ = load("holdout", "tree", ALL)
meta_ho = metadata("holdout").reindex(X_ho.index)
meta_tr = metadata("train")
seen_k1 = set(meta_tr["k1"].dropna())
seg_cols = {
    "Product": X_ho["ProductCD"].astype(str),
    "Identity data": np.where(X_ho["has_identity"] > 0, "present", "missing"),
    "Billing address": np.where(X_ho["addr1"].isna(), "missing", "present"),
    "Account seen in training": np.where(meta_ho["k1"].isna(), "no key",
                                         np.where(meta_ho["k1"].isin(seen_k1), "seen", "new")),
}
segments = []
for seg, values in seg_cols.items():
    values = pd.Series(values, index=X_ho.index)
    for level in sorted(values.unique()):
        m = (values == level).to_numpy()
        if y_ho[m].sum() < 30:
            continue
        row = {"segment": seg, "level": level, "rows": int(m.sum()), "fraud_rate": float(y_ho[m].mean())}
        for k in ("lgbm_final", "net", "logreg"):
            row[k] = float(average_precision_score(y_ho[m], ho_scores[k][m]))
        segments.append(row)

meta_va = metadata("validation").reindex(y_va.index)
weekly = []
for split, dt_, yy, ss in (("validation", meta_va.TransactionDT, y_va.to_numpy(), s_va),
                           ("holdout", meta_ho.TransactionDT, y_ho, s_ho)):
    week = (dt_.to_numpy() // (7 * 86400)).astype(int)
    for w in np.unique(week):
        m = week == w
        if yy[m].sum() >= 30:
            weekly.append({"split": split, "week": int(w), "rows": int(m.sum()), "fraud_rate": float(yy[m].mean()),
                           "ap": float(average_precision_score(yy[m], ss[m]))})

# ----------------------------------------------------------------------------- global SHAP (holdout sample)
booster = lgb.Booster(model_file=str(ARTIFACT_DIR / "lightgbm_final.txt"))
idx = rng.choice(len(X_ho), size=min(20000, len(X_ho)), replace=False)
contrib = booster.predict(X_ho.iloc[idx], pred_contrib=True)[:, :-1]
mean_abs = pd.Series(np.abs(contrib).mean(0), index=booster.feature_name()).sort_values(ascending=False)
fd = pd.read_csv(FE_DIR / "feature_dictionary.csv").set_index("feature")["family"]


def family(f):
    fam = fd.get(f, "original")
    if fam != "original":
        return {"history_k1": "account history", "history_k2": "account history", "velocity": "account history",
                "amount_deviation": "account history", "repeat_amount": "account history",
                "behavior_new_value": "account history", "missing_blocks": "missingness",
                "missing_counts": "missingness", "missing_clusters": "missingness",
                "target_encoding": "target encoding", "frequency": "frequency encoding"}.get(fam, "other engineered")
    for p, name in (("V", "V (Vesta)"), ("C", "C (counts)"), ("D", "D (time deltas)"), ("M", "M (match checks)"),
                    ("id_", "identity / device")):
        if f.startswith(p) and (p == "id_" or f[1:].isdigit()):
            return name
    return "card / address / email / amount"


shap_family = mean_abs.groupby(mean_abs.index.map(family)).sum().sort_values(ascending=False)

# ----------------------------------------------------------------------------- PR curves (downsampled)
pr_curves = {}
for k in ("lgbm_final", "xgb_codes", "net", "logreg"):
    p, r, _ = precision_recall_curve(y_ho, ho_scores[k])
    keep = np.unique(np.linspace(0, len(p) - 1, 300).astype(int))
    pr_curves[k] = {"precision": p[keep].round(4).tolist(), "recall": r[keep].round(4).tolist()}

results = {
    "final_model": final_name, "network": net_name, "tree_decision": tree_decision, "net_decision": net_decision,
    "rows": {"train": 472432, "validation": int(len(y_va)), "holdout": int(len(y_ho))},
    "comparison": comparison, "net_holdout_seed_ap": net_seed_ap, "thresholds": thresholds,
    "holdout_at_threshold": at_threshold, "segments": segments, "weekly": weekly,
    "shap_top": [{"feature": f, "mean_abs": float(v)} for f, v in mean_abs.head(20).items()],
    "shap_family": [{"family": f, "mean_abs": float(v)} for f, v in shap_family.items()],
    "pr_curves": pr_curves,
}
(APP_DATA_DIR / "results.json").write_text(json.dumps(results, indent=1))

# ----------------------------------------------------------------------------- app tables
hs = pd.DataFrame({"TransactionID": meta_ho["TransactionID"].to_numpy() if "TransactionID" in meta_ho else X_ho.index,
                   "day": (meta_ho.TransactionDT.to_numpy() // 86400).astype(int), "score": s_ho.astype("float32"),
                   "is_fraud": y_ho.astype("int8"), "amount": amt_ho.astype("float32"),
                   "product": X_ho["ProductCD"].astype(str).to_numpy()})
hs.to_parquet(APP_DATA_DIR / "holdout_scores.parquet", index=False)

fraud_idx = np.flatnonzero(y_ho == 1); legit_idx = np.flatnonzero(y_ho == 0)
pick = np.r_[rng.choice(fraud_idx, 600, replace=False), rng.choice(legit_idx, 2400, replace=False)]
sample = X_ho.iloc[np.sort(pick)].copy()
sample.insert(0, "is_fraud", y_ho[np.sort(pick)].astype("int8"))
sample.insert(0, "TransactionID", hs.TransactionID.to_numpy()[np.sort(pick)])
sample.to_parquet(APP_DATA_DIR / "transactions.parquet")
print(f"bundle written to {APP_DATA_DIR}: final AP holdout {comparison[0]['holdout_pr_auc']:.4f}; "
      f"threshold review rate on holdout {at_threshold['review_rate']:.3%}")
for f in sorted(APP_DATA_DIR.iterdir()):
    print(f"  {f.name:28s} {f.stat().st_size/1e6:6.2f} MB")
