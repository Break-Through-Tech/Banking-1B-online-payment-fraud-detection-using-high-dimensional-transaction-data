"""Final-stage tree models: tune, freeze, then score the untouched holdout exactly once.

Run from the repo root:   .venv/bin/python fraud-system/model/train_trees.py
Every step caches its output under outputs/final/trees/, so re-running skips finished work.

Steps
  1. LightGBM with the team's Track A settings, seeds 0/1/2 (validation only).
  2. A small Optuna search (validation AP, learning rate 0.1 for speed).
  3. The best Optuna settings at learning rate 0.05, seeds 0/1/2.
  4. Decision rule: adopt the tuned settings only if they beat the team settings on all three paired seeds.
     The chosen seed-0 model is frozen and copied to fraud-system/model/artifacts/.
  5. Comparison models with the frozen settings: LightGBM on `raw` and `all_no_history` (does account
     history help?), XGBoost (integer-coded categoricals, Jennifer's final settings), logistic regression.
  6. Holdout: every frozen model scores the 59,054 holdout transactions once. Nothing is re-chosen afterwards.
"""
from __future__ import annotations

import datetime as dt
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (ARTIFACT_DIR, FE_DIR, OUT_DIR, evaluate, feature_set, load, read_score,  # noqa: E402
                    save_predictions)

import lightgbm as lgb  # noqa: E402

TREE_DIR = OUT_DIR / "trees"
MODEL_DIR = TREE_DIR / "models"
for d in (TREE_DIR, MODEL_DIR, ARTIFACT_DIR):
    d.mkdir(parents=True, exist_ok=True)

N_JOBS = 8
SEEDS = [0, 1, 2]
OPTUNA_TRIALS = 20
TEAM_PARAMS = dict(objective="binary", metric="average_precision", n_estimators=6000, learning_rate=0.05,
                   num_leaves=63, min_child_samples=100, subsample=0.8, subsample_freq=1,
                   colsample_bytree=0.5, reg_lambda=1.0)


def log(msg):
    print(f"[{dt.datetime.now():%H:%M:%S}] {msg}", flush=True)


# ----------------------------------------------------------------------------- data (loaded once)
ALL = feature_set("all")
X_tr, y_tr = load("train", "tree", ALL)
X_va, y_va = load("validation", "tree", ALL)
amt_va = X_va["TransactionAmt"].to_numpy(float)
log(f"train {X_tr.shape} | validation {X_va.shape} (holdout not loaded yet)")


def fit_lgbm(name, params, seed, cols=ALL):
    """Fit (or load) one LightGBM model with early stopping on validation; returns validation AP."""
    pred_file, info_file, model_file = (TREE_DIR / f"{name}__s{seed}_val.parquet",
                                        TREE_DIR / f"{name}__s{seed}.json", MODEL_DIR / f"{name}__s{seed}.txt")
    if pred_file.exists() and info_file.exists() and model_file.exists():
        info = json.loads(info_file.read_text())
        log(f"{name} seed {seed}: cached (val AP {info['val_ap']:.4f})")
        return info
    t0 = time.perf_counter()
    m = lgb.LGBMClassifier(**params, random_state=seed, n_jobs=N_JOBS, verbosity=-1)
    m.fit(X_tr[cols], y_tr, eval_set=[(X_va[cols], y_va)],
          callbacks=[lgb.early_stopping(100 if params["learning_rate"] <= 0.05 else 50,
                                        first_metric_only=True, verbose=False)])
    score = m.predict_proba(X_va[cols])[:, 1]
    save_predictions(pred_file, X_va.index, y_va, score)
    m.booster_.save_model(str(model_file), num_iteration=m.best_iteration_)
    info = {"name": name, "seed": seed, "params": params, "n_features": len(cols),
            "best_iteration": int(m.best_iteration_), "seconds": time.perf_counter() - t0,
            "val_ap": float(evaluate(y_va, score, amt_va)["pr_auc"])}
    info_file.write_text(json.dumps(info, indent=1))
    log(f"{name} seed {seed}: val AP {info['val_ap']:.4f} | {info['best_iteration']} trees | {info['seconds']/60:.1f} min")
    return info


# ----------------------------------------------------------------------------- 1. team settings, 3 seeds
team = [fit_lgbm("lgbm_team", TEAM_PARAMS, s) for s in SEEDS]

# ----------------------------------------------------------------------------- 2. Optuna search
study_file = TREE_DIR / "optuna_trials.csv"
if study_file.exists():
    trials = pd.read_csv(study_file)
    log(f"Optuna: cached {len(trials)} trials")
else:
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    def objective(trial):
        p = dict(objective="binary", metric="average_precision", n_estimators=3000, learning_rate=0.1,
                 num_leaves=trial.suggest_int("num_leaves", 31, 255, log=True),
                 min_child_samples=trial.suggest_int("min_child_samples", 20, 400, log=True),
                 subsample=trial.suggest_float("subsample", 0.6, 1.0), subsample_freq=1,
                 colsample_bytree=trial.suggest_float("colsample_bytree", 0.2, 0.8),
                 reg_lambda=trial.suggest_float("reg_lambda", 1e-2, 30.0, log=True),
                 min_split_gain=trial.suggest_float("min_split_gain", 0.0, 1.0))
        m = lgb.LGBMClassifier(**p, random_state=0, n_jobs=N_JOBS, verbosity=-1)
        m.fit(X_tr, y_tr, eval_set=[(X_va, y_va)],
              callbacks=[lgb.early_stopping(50, first_metric_only=True, verbose=False)])
        ap = float(evaluate(y_va, m.predict_proba(X_va)[:, 1], amt_va)["pr_auc"])
        trial.set_user_attr("best_iteration", int(m.best_iteration_))
        log(f"  trial {trial.number:2d}: AP {ap:.4f} | {m.best_iteration_} trees | {trial.params}")
        return ap

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=0))
    # Trial 0 = the team settings at the search learning rate, so the search starts from the known baseline
    study.enqueue_trial(dict(num_leaves=63, min_child_samples=100, subsample=0.8, colsample_bytree=0.5,
                             reg_lambda=1.0, min_split_gain=0.0))
    study.optimize(objective, n_trials=OPTUNA_TRIALS)
    trials = study.trials_dataframe()
    trials.to_csv(study_file, index=False)

best = trials.sort_values("value", ascending=False).iloc[0]
best_params = {k.replace("params_", ""): best[k] for k in trials.columns if k.startswith("params_")}
for k in ("num_leaves", "min_child_samples"):
    best_params[k] = int(best_params[k])
log(f"Optuna best (lr 0.1): AP {best['value']:.4f} with {best_params}")

# ----------------------------------------------------------------------------- 3. tuned settings, 3 seeds
TUNED_PARAMS = dict(objective="binary", metric="average_precision", n_estimators=6000, learning_rate=0.05,
                    subsample_freq=1, **best_params)
tuned = [fit_lgbm("lgbm_tuned", TUNED_PARAMS, s) for s in SEEDS]

# ----------------------------------------------------------------------------- 4. decision + freeze
diffs = [t["val_ap"] - b["val_ap"] for t, b in zip(tuned, team)]
adopt = all(d > 0 for d in diffs)
chosen_name, chosen_params = ("lgbm_tuned", TUNED_PARAMS) if adopt else ("lgbm_team", TEAM_PARAMS)
decision = {"team_val_ap": [b["val_ap"] for b in team], "tuned_val_ap": [t["val_ap"] for t in tuned],
            "paired_diff": diffs, "adopt_tuned": adopt, "chosen": chosen_name, "chosen_params": chosen_params,
            "rule": "adopt tuned settings only if they beat team settings on all 3 paired seeds"}
(TREE_DIR / "decision.json").write_text(json.dumps(decision, indent=1))
log(f"Tuned minus team, per seed: {np.round(diffs, 4).tolist()} -> chosen: {chosen_name}")

final_model = MODEL_DIR / f"{chosen_name}__s0.txt"
shutil.copy(final_model, ARTIFACT_DIR / "lightgbm_final.txt")
log(f"Frozen model copied to {ARTIFACT_DIR / 'lightgbm_final.txt'}")

# ----------------------------------------------------------------------------- 5. comparison models
# Does account history (k1/k2 history, velocity, behaviour) help? Same frozen settings, fewer columns.
fit_lgbm("lgbm_raw", chosen_params, 0, feature_set("raw"))
fit_lgbm("lgbm_no_history", chosen_params, 0, feature_set("all_no_history"))

# XGBoost, Jennifer's final settings (integer-coded categoricals, learning rate 0.05, patience 100)
cat_cols = [c for c in ALL if isinstance(X_tr[c].dtype, pd.CategoricalDtype)]
train_categories = {c: X_tr[c].cat.categories for c in cat_cols}


def int_codes(X):
    X = X.copy()
    for c in cat_cols:
        X[c] = pd.Categorical(X[c].astype(object), categories=train_categories[c]).codes
        X[c] = X[c].replace(-1, np.nan).astype("float32")
    for c in X.columns:
        if pd.api.types.is_bool_dtype(X[c]):
            X[c] = X[c].astype("int8")
    return X


xgb_file = MODEL_DIR / "xgb_codes__s0.json"
if not xgb_file.exists():
    from xgboost import XGBClassifier
    t0 = time.perf_counter()
    xgb = XGBClassifier(objective="binary:logistic", eval_metric="aucpr", n_estimators=4000, learning_rate=0.05,
                        max_depth=6, min_child_weight=10, subsample=0.8, colsample_bytree=0.5, reg_lambda=1.0,
                        tree_method="hist", max_bin=256, early_stopping_rounds=100, random_state=0, n_jobs=N_JOBS)
    Xtr_codes, Xva_codes = int_codes(X_tr), int_codes(X_va)
    xgb.fit(Xtr_codes, y_tr, eval_set=[(Xva_codes, y_va)], verbose=False)
    score = xgb.predict_proba(Xva_codes)[:, 1]
    save_predictions(TREE_DIR / "xgb_codes__s0_val.parquet", X_va.index, y_va, score)
    xgb.save_model(str(xgb_file))
    info = {"best_iteration": int(xgb.best_iteration), "seconds": time.perf_counter() - t0,
            "val_ap": float(evaluate(y_va, score, amt_va)["pr_auc"])}
    (TREE_DIR / "xgb_codes__s0.json").write_text(json.dumps(info, indent=1))
    log(f"XGBoost: val AP {info['val_ap']:.4f} | {info['best_iteration']} trees | {info['seconds']/60:.1f} min")
    del Xtr_codes, Xva_codes
else:
    log("XGBoost: cached")

# Logistic regression on the numeric (nn) table, team Track B settings
lr_file = MODEL_DIR / "logreg__s0.joblib"
if not lr_file.exists():
    import joblib
    from sklearn.linear_model import LogisticRegression
    Xn_tr, _ = load("train", "nn"); Xn_va, _ = load("validation", "nn")
    t0 = time.perf_counter()
    lr = LogisticRegression(C=0.1, max_iter=1500, class_weight="balanced").fit(Xn_tr, y_tr)
    score = lr.predict_proba(Xn_va)[:, 1]
    save_predictions(TREE_DIR / "logreg__s0_val.parquet", Xn_va.index, y_va, score)
    joblib.dump(lr, lr_file)
    log(f"Logistic regression: val AP {evaluate(y_va, score, amt_va)['pr_auc']:.4f} | "
        f"{(time.perf_counter() - t0)/60:.1f} min")
    del Xn_tr, Xn_va
else:
    log("Logistic regression: cached")

# ----------------------------------------------------------------------------- 6. holdout, scored once
record_file = TREE_DIR / "holdout_record.json"
hold_file = TREE_DIR / "holdout_predictions.parquet"
if hold_file.exists():
    log("Holdout already scored; not re-scoring (one look only).")
    sys.exit(0)

del X_tr
X_ho, y_ho = load("holdout", "tree", ALL)
scores = {}
for name, cols in [(chosen_name, ALL), ("lgbm_raw", feature_set("raw")),
                   ("lgbm_no_history", feature_set("all_no_history"))]:
    booster = lgb.Booster(model_file=str(MODEL_DIR / f"{name}__s0.txt"))
    scores[name] = booster.predict(X_ho[cols])
scores["lgbm_team_settings"] = lgb.Booster(model_file=str(MODEL_DIR / "lgbm_team__s0.txt")).predict(X_ho)

from xgboost import XGBClassifier  # noqa: E402
xgb = XGBClassifier(); xgb.load_model(str(xgb_file))
scores["xgb_codes"] = xgb.predict_proba(int_codes(X_ho))[:, 1]

import joblib  # noqa: E402
Xn_ho, _ = load("holdout", "nn")
assert Xn_ho.index.equals(X_ho.index)
scores["logreg"] = joblib.load(lr_file).predict_proba(Xn_ho)[:, 1]

out = pd.DataFrame({"row_index": X_ho.index, "y": y_ho.to_numpy(), "amount": X_ho["TransactionAmt"].to_numpy(float),
                    **{f"score_{k}": v for k, v in scores.items()}})
out.to_parquet(hold_file)
record_file.write_text(json.dumps({"scored_at": dt.datetime.now().isoformat(timespec="seconds"),
                                   "final_model": chosen_name, "models": list(scores),
                                   "rows": int(len(X_ho)), "fraud_rate": float(y_ho.mean())}, indent=1))
for k, v in scores.items():
    log(f"HOLDOUT {k:20s} AP {evaluate(y_ho, v, out.amount)['pr_auc']:.4f}")
log("done")
