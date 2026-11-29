"""Shared paths, data loading and the team's evaluation metrics.

Every number in the final evaluation goes through `evaluate()`, which is copied unchanged from the
team's baseline notebook (Section 3), so final results are comparable with the October/November work.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

REPO = Path(__file__).resolve().parents[2]
FE_DIR = REPO / "outputs" / "feature_engineering" / "fe_final_v1"   # written by the feature-engineering notebook
OUT_DIR = REPO / "outputs" / "final"                                # final-stage predictions, models, logs (gitignored)
ARTIFACT_DIR = REPO / "fraud-system" / "model" / "artifacts"        # frozen model shipped with the demo app
APP_DATA_DIR = REPO / "fraud-system" / "app" / "demo"               # small demo bundle read by the Streamlit app

FORBIDDEN = {"isFraud", "TransactionID", "TransactionDT"}
FPR_TARGETS = [0.001, 0.005, 0.01]
DETECTION_TARGETS = [0.50, 0.60, 0.70, 0.80, 0.90]
REVIEW_RATES = [0.01, 0.02, 0.05, 0.10, 0.20]
REVIEW_BUDGET = 0.05          # analysts review the riskiest 5% of transactions (the team's standard budget)

HEADLINE = ["pr_auc", "roc_auc", "ks", "recall_at_1pct_fpr", "tfpr_at_50pct_detection",
            "tfpr_at_80pct_detection", "fraud_cases_top5pct", "fraud_dollars_top5pct"]


def manifest() -> dict:
    return json.loads((FE_DIR / "manifest.json").read_text())


def feature_set(name: str) -> list[str]:
    return manifest()["feature_sets"][name]


def load(split: str, kind: str = "tree", columns: list[str] | None = None):
    """Load one split ('train', 'validation', 'holdout') of the 'tree' or 'nn' table with its labels."""
    X = pd.read_parquet(FE_DIR / f"X_{kind}_{split}.parquet", columns=columns)
    y = pd.read_parquet(FE_DIR / f"y_{split}.parquet")["isFraud"]
    assert X.index.equals(y.index), f"rows and labels misaligned for {kind}/{split}"
    assert FORBIDDEN.isdisjoint(X.columns), f"forbidden predictor in {kind}/{split}"
    return X, y


def metadata(split: str) -> pd.DataFrame:
    return pd.read_parquet(FE_DIR / f"metadata_{split}.parquet")


# ----------------------------------------------------------------------------- team metrics (unchanged)
def ranked_operating_points(y, score):
    y = np.asarray(y, dtype=int); s = np.asarray(score, dtype=float)
    if len(y) != len(s) or not np.isfinite(s).all():
        raise ValueError("Scores must be finite and aligned to labels")
    order = np.argsort(-s, kind="stable")
    y_sort, s_sort = y[order], s[order]
    n_fraud = int(y.sum()); n_legit = len(y) - n_fraud
    group_end = np.r_[np.flatnonzero(np.diff(s_sort) != 0), len(s_sort) - 1]
    tp = np.cumsum(y_sort)[group_end]; flagged = group_end + 1; fp = flagged - tp
    return pd.DataFrame({"threshold": s_sort[group_end], "tp": tp, "fp": fp,
                         "recall": tp / n_fraud, "fpr": fp / n_legit,
                         "tfpr": np.divide(fp, tp, out=np.full(len(tp), np.nan), where=tp > 0),
                         "review_rate": flagged / len(y)})


def evaluate(y, score, amount):
    y = np.asarray(y, dtype=int); s = np.asarray(score, dtype=float); amt = np.asarray(amount, dtype=float)
    op = ranked_operating_points(y, s)
    roc_fpr, roc_tpr, _ = roc_curve(y, s)
    out = {"fraud_rate": y.mean(), "pr_auc": average_precision_score(y, s),
           "roc_auc": roc_auc_score(y, s), "ks": float(np.max(roc_tpr - roc_fpr))}
    for budget in FPR_TARGETS:
        allowed = op.loc[op.fpr <= budget, "recall"]
        out[f"recall_at_{budget * 100:g}pct_fpr"] = float(allowed.max()) if len(allowed) else 0.0
    for target in DETECTION_TARGETS:
        eligible = op.loc[op.recall >= target]
        first = eligible.iloc[0] if len(eligible) else None
        suffix = f"{int(target * 100)}pct_detection"
        out[f"tfpr_at_{suffix}"] = float(first.tfpr) if first is not None else np.nan
        out[f"review_rate_at_{suffix}"] = float(first.review_rate) if first is not None else np.nan
    order = np.argsort(-s, kind="stable"); ys, amts = y[order], amt[order]
    n_fraud = int(y.sum()); total_fraud_amt = float(np.sum(amt * y))
    for k in REVIEW_RATES:
        top_n = max(1, int(round(len(y) * k)))
        out[f"fraud_cases_top{k * 100:g}pct"] = float(ys[:top_n].sum() / n_fraud)
        out[f"fraud_dollars_top{k * 100:g}pct"] = float((ys[:top_n] * amts[:top_n]).sum()) / total_fraud_amt
    return out


def save_predictions(path: Path, index, y, score):
    pd.DataFrame({"row_index": np.asarray(index), "y": np.asarray(y), "score": np.asarray(score)}).to_parquet(path)


def read_score(path: Path, expected_index=None) -> np.ndarray:
    df = pd.read_parquet(path)
    if expected_index is not None:
        assert np.array_equal(df.row_index.to_numpy(), np.asarray(expected_index)), f"rows misaligned in {path.name}"
    return df["score"].to_numpy()
