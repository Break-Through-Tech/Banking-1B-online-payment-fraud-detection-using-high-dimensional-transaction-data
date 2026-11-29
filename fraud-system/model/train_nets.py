"""Final-stage neural networks (Eric's November models), then one holdout look for the chosen network.

Run from the repo root:   .venv/bin/python fraud-system/model/train_nets.py
Runs in its own process: on macOS, PyTorch and LightGBM ship different OpenMP libraries and can deadlock together.

Open item from November: "combine what helped (embeddings + fraud weighting), 3 seeds".
  mlp_small_emb           256-128 MLP + category embeddings (November's best network)
  mlp_small_emb_weighted  the same + fraud rows weighted 5.24x (the train non-fraud/fraud ratio / 5)
Pre-declared rule: the configuration with the higher 3-seed mean validation AP is the deep-learning
model; only that one scores the holdout (all 3 seeds, reported as mean +/- std).
"""
from __future__ import annotations

import copy
import datetime as dt
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import OUT_DIR, evaluate, load, manifest, save_predictions  # noqa: E402

NET_DIR = OUT_DIR / "nets"
NET_DIR.mkdir(parents=True, exist_ok=True)
torch.set_num_threads(3)
SEEDS = [0, 1, 2]
MIN_LEVEL_COUNT = 20
ID_LIKE_NUMERIC = ["card1", "card2", "card3", "card5", "addr1", "addr2"]


def log(msg):
    print(f"[{dt.datetime.now():%H:%M:%S}] {msg}", flush=True)


# ----------------------------------------------------------------------------- data
Xn_tr, y_tr = load("train", "nn"); Xn_va, y_va = load("validation", "nn")
Xt_tr, _ = load("train", "tree"); Xt_va, _ = load("validation", "tree")
amt_va = Xt_va["TransactionAmt"].to_numpy(float)
man = manifest()
onehot = set(man["nn_track"]["onehot_columns"])
emb_cols = [c for c in man["categorical_columns"] if c not in onehot] + ID_LIKE_NUMERIC
emb_cols = [c for c in emb_cols if c in Xt_tr.columns]


def as_labels(s):
    return pd.Series(np.where(s.isna(), "__MISSING__", s.astype("object").astype(str)), index=s.index)


KEPT = {}
for c in emb_cols:
    counts = as_labels(Xt_tr[c]).value_counts()
    KEPT[c] = counts.index[counts >= MIN_LEVEL_COUNT]          # mapping learned on TRAIN only


def cat_index(Xt):
    return np.stack([pd.Categorical(as_labels(Xt[c]), categories=KEPT[c]).codes.astype(np.int64) + 1
                     for c in emb_cols], axis=1)


CAT_LEVELS = [len(KEPT[c]) + 1 for c in emb_cols]
Tn_tr = torch.from_numpy(Xn_tr.to_numpy(np.float32, copy=True)); Tn_va = torch.from_numpy(Xn_va.to_numpy(np.float32, copy=True))
Tc_tr = torch.as_tensor(cat_index(Xt_tr)); Tc_va = torch.as_tensor(cat_index(Xt_va))
Ty_tr = torch.from_numpy(y_tr.to_numpy(np.float32, copy=True))
POS_WEIGHT = float((1 - y_tr.mean()) / y_tr.mean() / 5)
del Xt_tr
log(f"tensors ready: numeric {tuple(Tn_tr.shape)}, categories {tuple(Tc_tr.shape)}; pos_weight {POS_WEIGHT:.2f}")


# ----------------------------------------------------------------------------- model (Eric's, unchanged)
def emb_dim(n):
    return int(min(16, round(1.6 * n ** 0.56)))


class TabularMLP(nn.Module):
    def __init__(self, n_num, hidden=(256, 128), dropout=0.2, cat_levels=()):
        super().__init__()
        self.embs = nn.ModuleList([nn.Embedding(n, emb_dim(n)) for n in cat_levels])
        d = n_num + sum(emb_dim(n) for n in cat_levels)
        layers = []
        for h in hidden:
            layers += [nn.Linear(d, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(dropout)]
            d = h
        layers.append(nn.Linear(d, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x_num, x_cat):
        x = torch.cat([x_num] + [e(x_cat[:, i]) for i, e in enumerate(self.embs)], dim=1)
        return self.net(x).squeeze(1)


@torch.no_grad()
def predict(model, Xn, Xc, batch=16384):
    model.eval()
    return torch.cat([torch.sigmoid(model(Xn[i:i + batch], Xc[i:i + batch])) for i in range(0, len(Xn), batch)]).numpy()


def train(pos_weight, seed, lr=1e-3, weight_decay=1e-5, batch=2048, max_epochs=25, patience=4):
    torch.manual_seed(seed); np.random.seed(seed)
    model = TabularMLP(Tn_tr.shape[1], (256, 128), 0.2, CAT_LEVELS)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight))
    gen = torch.Generator().manual_seed(seed)
    best, bad, history = {"ap": -1.0}, 0, []
    for epoch in range(1, max_epochs + 1):
        model.train(); total = 0.0
        perm = torch.randperm(len(Tn_tr), generator=gen)
        for i in range(0, len(perm), batch):
            idx = perm[i:i + batch]
            loss = loss_fn(model(Tn_tr[idx], Tc_tr[idx]), Ty_tr[idx])
            opt.zero_grad(); loss.backward(); opt.step()
            total += loss.item() * len(idx)
        score = predict(model, Tn_va, Tc_va)
        ap = average_precision_score(y_va, score)
        history.append({"epoch": epoch, "train_loss": total / len(perm), "val_ap": ap})
        if ap > best["ap"]:
            best = {"ap": ap, "epoch": epoch, "state": copy.deepcopy(model.state_dict()), "score": score}; bad = 0
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best["state"])
    return model, best, history


CONFIGS = {"mlp_small_emb": 1.0, "mlp_small_emb_weighted": POS_WEIGHT}
summary = {}
for name, pw in CONFIGS.items():
    aps = []
    for seed in SEEDS:
        state_file, info_file = NET_DIR / f"{name}__s{seed}.pt", NET_DIR / f"{name}__s{seed}.json"
        if state_file.exists() and info_file.exists():
            info = json.loads(info_file.read_text())
        else:
            t0 = time.perf_counter()
            model, best, history = train(pw, seed)
            torch.save(model.state_dict(), state_file)
            save_predictions(NET_DIR / f"{name}__s{seed}_val.parquet", Xn_va.index, y_va, best["score"])
            info = {"name": name, "seed": seed, "pos_weight": pw, "best_epoch": best["epoch"],
                    "val_ap": float(evaluate(y_va, best["score"], amt_va)["pr_auc"]),
                    "seconds": time.perf_counter() - t0, "history": history}
            info_file.write_text(json.dumps(info, indent=1))
        aps.append(info["val_ap"])
        log(f"{name} seed {seed}: val AP {info['val_ap']:.4f} (best epoch {info['best_epoch']})")
    summary[name] = {"val_ap": aps, "mean": float(np.mean(aps)), "std": float(np.std(aps, ddof=1))}

chosen = max(summary, key=lambda k: summary[k]["mean"])
summary["chosen"] = chosen
summary["rule"] = "higher 3-seed mean validation AP"
(NET_DIR / "decision.json").write_text(json.dumps(summary, indent=1))
log(f"chosen network: {chosen} ({summary[chosen]['mean']:.4f} +/- {summary[chosen]['std']:.4f})")

# ----------------------------------------------------------------------------- holdout, scored once
hold_file = NET_DIR / "holdout_predictions.parquet"
if hold_file.exists():
    log("Holdout already scored for the network; not re-scoring.")
    sys.exit(0)
Xn_ho, y_ho = load("holdout", "nn"); Xt_ho, _ = load("holdout", "tree")
Tn_ho = torch.from_numpy(Xn_ho.to_numpy(np.float32, copy=True)); Tc_ho = torch.as_tensor(cat_index(Xt_ho))
out = {"row_index": Xn_ho.index, "y": y_ho.to_numpy()}
for seed in SEEDS:
    model = TabularMLP(Tn_tr.shape[1], (256, 128), 0.2, CAT_LEVELS)
    model.load_state_dict(torch.load(NET_DIR / f"{chosen}__s{seed}.pt"))
    out[f"score_s{seed}"] = predict(model, Tn_ho, Tc_ho)
    log(f"HOLDOUT {chosen} seed {seed}: AP {average_precision_score(y_ho, out[f'score_s{seed}']):.4f}")
pd.DataFrame(out).to_parquet(hold_file)
log("done")
