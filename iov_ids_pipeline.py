"""
Reproducible evaluation pipeline for CAN-bus intrusion detection on CICIoV2024 (Ford)
with cross-vehicle transfer to Car-Hacking (Hyundai YF Sonata).

Every number reported in the thesis / paper is written by this script to results/.
Run:  python iov_ids_pipeline.py            (full run, CPU, ~1-2 h)
      python iov_ids_pipeline.py --quick    (smoke test, few minutes)

Experiments
  E0  Dataset audit: raw vs. unique (CAN ID + 8-byte payload) signatures, per class, both datasets.
  E1  Evaluation-protocol study ("accuracy trap") with IDENTICAL model settings under
        P1 random frame-level split on raw frames            (duplicates cross the split)
        P2 signature-grouped split on raw frames             (no signature in both train and test)
        P3 deduplicated stratified CV on unique signatures   (CAD)
  E2  Model comparison under P3, repeated stratified 5-fold CV (R seeds), pooled out-of-fold metrics,
      corrected resampled t-test (Nadeau & Bengio, 2003) and Wilcoxon signed-rank on fold scores.
  E3  Ablation under P3: feature groups and cost-sensitive loss.
  E4  Cross-vehicle transfer Ford -> Hyundai (unsupervised domain adaptation with a gradient reversal layer),
      Hyundai split into a disjoint unlabeled adaptation half and an evaluation half; R seeds.
  E5  Explainability: KernelSHAP / LIME on the attack score, cross-domain attribution consistency
      (X_cs, top-K overlap) reported against its exact chance level, plus Spearman rank correlation.
  E6  Efficiency: parameter count, FP32 size, single-frame CPU latency and batched throughput.

Design notes
  * CICIoV2024 decimal CSVs carry no timestamps and are split per class, so row order is NOT
    capture time. No sliding windows or cross-row features are used; each frame is classified on its own.
  * Scalers are always fit on the training portion only (target-domain scaler on the unlabeled
    adaptation half only).
"""

import argparse
import hashlib
import json
import math
import os
import platform
import random
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import torch
import torch.nn as nn
import torch.nn.functional as F
import xgboost as xgb
from lime.lime_tabular import LimeTabularExplainer
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from torch.autograd import Function

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DATA_ROOT = BASE_DIR / "dataset"
OUT_DIR = BASE_DIR / "results"
FIG_DIR = OUT_DIR / "figures"

CIC_CLASSES = ["BENIGN", "DoS", "GAS", "RPM", "SPEED", "STEERING_WHEEL"]
N_CLS = len(CIC_CLASSES)
FEATURE_NAMES = ["ID", "D0", "D1", "D2", "D3", "D4", "D5", "D6", "D7",
                 "Entropy", "Variance", "Mean", "NumZeros"]
N_FEAT = len(FEATURE_NAMES)
IDX_ID = [0]
IDX_BYTES = list(range(1, 9))
IDX_STATS = list(range(9, 13))

CFG = dict(
    epochs=40,
    batch_size=256,
    lr=1e-3,
    weight_decay=1e-4,
    d_model=32,
    n_heads=4,
    n_layers=2,
    dropout=0.1,
    grl_max_lambda=1.0,
    grl_dom_weight=0.3,
    repeats=5,          # repeated 5-fold CV seeds for P3
    raw_repeats=3,      # repeats for P1/P2
    raw_subsample=20000,
    car_rows_per_file=200000,
    xai_n_explain=80,
    xai_nsamples=300,
    k_top=3,
)

STAGE = "all"
DEVICE = torch.device("cpu")


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class Tee:
    def __init__(self, path):
        self.f = open(path, "w", encoding="utf-8")
        self.out = sys.stdout

    def write(self, s):
        self.out.write(s)
        self.f.write(s)
        self.f.flush()

    def flush(self):
        self.out.flush()
        self.f.flush()


# ---------------------------------------------------------------------------
# Data loading and Combined-Attribute Deduplication (CAD)
# ---------------------------------------------------------------------------
BYTE_COLS = [f"d{i}" for i in range(8)]
KEY_COLS = ["id"] + BYTE_COLS


def cad_deduplicate(df: pd.DataFrame, label_col: str = "label_idx") -> pd.DataFrame:
    """Keep a frame if its (ID, D0..D7) signature is new, or if it re-appears with a label different
    from the last label seen for that signature (label-transition preservation)."""
    state, keep = {}, []
    keys = df[KEY_COLS].to_numpy()
    labels = df[label_col].to_numpy()
    for i in range(len(df)):
        k = tuple(int(v) for v in keys[i])
        lbl = int(labels[i])
        if state.get(k) != lbl:
            keep.append(i)
            state[k] = lbl
    return df.iloc[keep].reset_index(drop=True)


def signature_ids(df: pd.DataFrame) -> np.ndarray:
    return pd.util.hash_pandas_object(df[KEY_COLS], index=False).to_numpy()


def load_ciciov2024():
    base = DATA_ROOT / "CICIoV2024" / "decimal"
    files = {
        "BENIGN": "decimal_benign.csv",
        "DoS": "decimal_DoS.csv",
        "GAS": "decimal_spoofing-GAS.csv",
        "RPM": "decimal_spoofing-RPM.csv",
        "SPEED": "decimal_spoofing-SPEED.csv",
        "STEERING_WHEEL": "decimal_spoofing-STEERING_WHEEL.csv",
    }
    dfs = []
    for idx, (cls, fname) in enumerate(files.items()):
        d = pd.read_csv(base / fname)
        d.columns = d.columns.str.strip()
        d = d.rename(columns={"ID": "id", **{f"DATA_{i}": f"d{i}" for i in range(8)}})[KEY_COLS].copy()
        d = d.apply(pd.to_numeric, errors="coerce").fillna(0).astype(np.int64)
        d["label_idx"] = idx
        dfs.append(d)
    df_raw = pd.concat(dfs, ignore_index=True)
    df_dedup = cad_deduplicate(df_raw)
    return df_raw, df_dedup


def _hex(series: pd.Series) -> np.ndarray:
    return series.astype(str).str.strip().apply(lambda s: int(s, 16) if s not in ("", "nan") else 0).to_numpy()


def load_car_hacking(rows_per_file: int):
    base = DATA_ROOT / "Car-Hacking_Dataset"
    files = [("DoS_dataset.csv", "DoS"), ("RPM_dataset.csv", "RPM"),
             ("gear_dataset.csv", "Gear"), ("Fuzzy_dataset.csv", "Fuzzy")]
    dfs = []
    for fname, atk in files:
        d = pd.read_csv(base / fname, header=None, nrows=rows_per_file, dtype=str)
        d = d[d[2].str.strip() == "8"]
        flag = d[11].astype(str).str.strip()
        d = d[flag.isin(["T", "R"])]
        flag = d[11].astype(str).str.strip()
        out = pd.DataFrame({"id": _hex(d[1])})
        for i in range(8):
            out[f"d{i}"] = _hex(d[3 + i])
        out["label_idx"] = (flag.to_numpy() == "T").astype(np.int64)
        out["attack_type"] = np.where(out["label_idx"] == 1, atk, "BENIGN")
        out["source_file"] = atk
        dfs.append(out)
    df_raw = pd.concat(dfs, ignore_index=True)
    df_dedup = cad_deduplicate(df_raw)
    return df_raw, df_dedup


def frame_features(df: pd.DataFrame) -> np.ndarray:
    """13 per-frame features: ID, D0..D7, Shannon entropy of the 8 bytes, variance, mean, #zero bytes.
    Entropy is computed per frame: H = -sum_v p(v) log2 p(v), p(v) = (#bytes equal to v)/8."""
    B = df[BYTE_COLS].to_numpy(dtype=np.float64)
    cnt = np.stack([(B == B[:, [k]]).sum(axis=1) for k in range(8)], axis=1)  # count of each position's value
    ent = -(np.log2(cnt / 8.0)).mean(axis=1)
    feats = np.column_stack([
        df["id"].to_numpy(dtype=np.float64), B, ent, B.var(axis=1), B.mean(axis=1), (B == 0).sum(axis=1)
    ])
    return feats.astype(np.float32)


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------
class GradReverse(Function):
    @staticmethod
    def forward(ctx, x, lambd):
        ctx.lambd = lambd
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return -ctx.lambd * g, None


class AttnBlock(nn.Module):
    def __init__(self, d, h, p):
        super().__init__()
        self.n1 = nn.LayerNorm(d)
        self.mha = nn.MultiheadAttention(d, h, dropout=p, batch_first=True)
        self.n2 = nn.LayerNorm(d)
        self.ffn = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Dropout(p), nn.Linear(2 * d, d))

    def forward(self, x, need_weights=False):
        a, w = self.mha(self.n1(x), self.n1(x), self.n1(x), need_weights=need_weights, average_attn_weights=True)
        x = x + a
        x = x + self.ffn(self.n2(x))
        return x, w


class BSAN(nn.Module):
    """Balanced Self-Attention Network: each input feature (CAN ID, each payload byte, each statistic)
    is embedded as a token; a [CLS] token attends over the feature tokens. 'Balanced' refers to the
    cost-sensitive loss used in training. With use_grl=True a domain discriminator is attached through
    a gradient reversal layer (GRL-BSAN)."""

    def __init__(self, n_tokens, n_classes, d=32, heads=4, layers=2, p=0.1):
        super().__init__()
        self.w = nn.Parameter(torch.randn(n_tokens, d) * 0.1)
        self.b = nn.Parameter(torch.zeros(n_tokens, d))
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        self.blocks = nn.ModuleList([AttnBlock(d, heads, p) for _ in range(layers)])
        self.norm = nn.LayerNorm(d)
        self.head = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Dropout(p), nn.Linear(d, n_classes))
        self.dom = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, 1))

    def encode(self, x, need_weights=False):
        tok = x.unsqueeze(-1) * self.w + self.b
        h = torch.cat([self.cls.expand(x.size(0), -1, -1), tok], dim=1)
        last_w = None
        for blk in self.blocks:
            h, last_w = blk(h, need_weights=need_weights)
        z = self.norm(h[:, 0])
        return (z, last_w) if need_weights else z

    def forward(self, x, lambd=0.0):
        z = self.encode(x)
        return self.head(z), self.dom(GradReverse.apply(z, lambd))


class MLP(nn.Module):
    def __init__(self, n_in, n_classes, h=64, p=0.1):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_in, h), nn.ReLU(), nn.Dropout(p), nn.Linear(h, h), nn.ReLU(),
                                 nn.Linear(h, n_classes))

    def forward(self, x):
        return self.net(x)


class CNN1D(nn.Module):
    def __init__(self, n_in, n_classes, c=32):
        super().__init__()
        self.c1 = nn.Conv1d(1, c, 3, padding=1)
        self.c2 = nn.Conv1d(c, c, 3, padding=1)
        self.fc = nn.Linear(c, n_classes)

    def forward(self, x):
        h = F.relu(self.c1(x.unsqueeze(1)))
        h = F.relu(self.c2(h)).mean(-1)
        return self.fc(h)


class LSTMNet(nn.Module):
    def __init__(self, n_in, n_classes, h=64):
        super().__init__()
        self.lstm = nn.LSTM(1, h, batch_first=True)
        self.fc = nn.Linear(h, n_classes)

    def forward(self, x):
        o, _ = self.lstm(x.unsqueeze(-1))
        return self.fc(o[:, -1])


def class_weights(y, n_classes):
    cnt = np.maximum(np.bincount(y, minlength=n_classes).astype(np.float64), 1.0)
    w = np.sqrt(len(y) / (n_classes * cnt))  # square-root inverse frequency
    return torch.tensor(w / w.mean(), dtype=torch.float32)


def _logits(model, X):
    out = model(X)
    return out[0] if isinstance(out, tuple) else out


def train_nn(model, X, y, n_classes, weighted, seed, epochs=None):
    seed_everything(seed)
    epochs = epochs or CFG["epochs"]
    opt = torch.optim.AdamW(model.parameters(), lr=CFG["lr"], weight_decay=CFG["weight_decay"])
    crit = nn.CrossEntropyLoss(weight=class_weights(y, n_classes) if weighted else None)
    Xt, yt = torch.tensor(X), torch.tensor(y, dtype=torch.long)
    g = torch.Generator().manual_seed(seed)
    model.train()
    for _ in range(epochs):
        perm = torch.randperm(len(Xt), generator=g)
        for i in range(0, len(Xt), CFG["batch_size"]):
            b = perm[i:i + CFG["batch_size"]]
            opt.zero_grad()
            loss = crit(_logits(model, Xt[b]), yt[b])
            loss.backward()
            opt.step()
    model.eval()
    return model


def train_grl(model, Xs, ys, Xt_unl, n_classes, seed, weighted=True, epochs=None, log=False):
    """DANN-style training: classification loss on labeled source + domain loss through a GRL on
    source vs. unlabeled target. lambda follows the schedule of Ganin et al. (2016)."""
    seed_everything(seed)
    epochs = epochs or CFG["epochs"]
    opt = torch.optim.AdamW(model.parameters(), lr=CFG["lr"], weight_decay=CFG["weight_decay"])
    crit = nn.CrossEntropyLoss(weight=class_weights(ys, n_classes) if weighted else None)
    bce = nn.BCEWithLogitsLoss()
    Xs_t, ys_t, Xt_t = torch.tensor(Xs), torch.tensor(ys, dtype=torch.long), torch.tensor(Xt_unl)
    g = torch.Generator().manual_seed(seed)
    hist = []
    for ep in range(epochs):
        model.train()
        p = ep / max(epochs - 1, 1)
        lambd = CFG["grl_max_lambda"] * (2.0 / (1.0 + math.exp(-10 * p)) - 1.0)
        perm = torch.randperm(len(Xs_t), generator=g)
        lc = ld = acc_d = 0.0
        steps = 0
        for i in range(0, len(Xs_t), CFG["batch_size"]):
            b = perm[i:i + CFG["batch_size"]]
            xt = Xt_t[torch.randint(0, len(Xt_t), (len(b),), generator=g)]
            opt.zero_grad()
            cls_s, dom_s = model(Xs_t[b], lambd)
            _, dom_t = model(xt, lambd)
            dl = torch.cat([torch.zeros(len(b), 1), torch.ones(len(b), 1)])
            dp = torch.cat([dom_s, dom_t])
            loss_c, loss_d = crit(cls_s, ys_t[b]), bce(dp, dl)
            (loss_c + CFG["grl_dom_weight"] * loss_d).backward()
            opt.step()
            lc += loss_c.item()
            ld += loss_d.item()
            acc_d += ((dp > 0).float() == dl).float().mean().item()
            steps += 1
        if log:
            hist.append(dict(epoch=ep + 1, grl_lambda=round(lambd, 4), cls_loss=lc / steps,
                             dom_loss=ld / steps, dom_acc=acc_d / steps))
    model.eval()
    return model, hist


@torch.no_grad()
def predict_proba_nn(model, X):
    model.eval()
    return F.softmax(_logits(model, torch.tensor(X)), dim=-1).numpy()


# ---------------------------------------------------------------------------
# Model zoo for the CICIoV2024 multi-class task
# ---------------------------------------------------------------------------
def build_and_predict(name, Xtr, ytr, Xte, seed, Xt_unl=None, feat_idx=None, weighted=None):
    """Returns class-probability matrix for Xte. Scaling is fit on Xtr only."""
    if feat_idx is not None:
        Xtr, Xte = Xtr[:, feat_idx], Xte[:, feat_idx]
        Xt_unl = Xt_unl[:, feat_idx] if Xt_unl is not None else None
    sc = StandardScaler().fit(Xtr)
    Xtr_s, Xte_s = sc.transform(Xtr).astype(np.float32), sc.transform(Xte).astype(np.float32)
    nf = Xtr.shape[1]
    if name == "ID-Lookup":
        # majority label per CAN ID in training data; unseen IDs -> BENIGN
        ids_tr, ids_te = Xtr[:, 0].astype(int), Xte[:, 0].astype(int)
        lut = pd.Series(ytr).groupby(ids_tr).agg(lambda s: s.value_counts().idxmax()).to_dict()
        pred = np.array([lut.get(i, 0) for i in ids_te])
        return np.eye(N_CLS)[pred]
    if name == "Signature-Lookup":
        # pure memorisation: majority label of the exact (ID, D0..D7) signature seen in training;
        # unseen signatures -> BENIGN
        lut = {}
        for row, lbl in zip(map(tuple, Xtr[:, :9].astype(np.int64)), ytr):
            lut.setdefault(row, []).append(lbl)
        lut = {k: max(set(v), key=v.count) for k, v in lut.items()}
        pred = np.array([lut.get(tuple(r), 0) for r in Xte[:, :9].astype(np.int64)])
        return np.eye(N_CLS)[pred]
    if name == "RandomForest":
        m = RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=seed, n_jobs=-1)
        m.fit(Xtr, ytr)
        return _full_proba(m.predict_proba(Xte), m.classes_)
    if name == "XGBoost":
        classes = np.unique(ytr)
        remap = {c: i for i, c in enumerate(classes)}
        sw = np.array([1.0 / np.mean(ytr == c) for c in ytr])
        m = xgb.XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1, random_state=seed,
                              n_jobs=8, eval_metric="mlogloss")
        m.fit(Xtr, np.vectorize(remap.get)(ytr), sample_weight=sw / sw.mean())
        return _full_proba(m.predict_proba(Xte), classes)
    if name == "MLP":
        return predict_proba_nn(train_nn(MLP(nf, N_CLS), Xtr_s, ytr, N_CLS, True, seed), Xte_s)
    if name == "1D-CNN":
        return predict_proba_nn(train_nn(CNN1D(nf, N_CLS), Xtr_s, ytr, N_CLS, True, seed), Xte_s)
    if name == "LSTM":
        return predict_proba_nn(train_nn(LSTMNet(nf, N_CLS), Xtr_s, ytr, N_CLS, True, seed), Xte_s)
    if name in ("Self-Attention", "BSAN"):
        w = (name == "BSAN") if weighted is None else weighted
        m = BSAN(nf, N_CLS, CFG["d_model"], CFG["n_heads"], CFG["n_layers"], CFG["dropout"])
        return predict_proba_nn(train_nn(m, Xtr_s, ytr, N_CLS, w, seed), Xte_s)
    if name == "GRL-BSAN":
        sct = StandardScaler().fit(Xt_unl)
        m = BSAN(nf, N_CLS, CFG["d_model"], CFG["n_heads"], CFG["n_layers"], CFG["dropout"])
        m, _ = train_grl(m, Xtr_s, ytr, sct.transform(Xt_unl).astype(np.float32), N_CLS, seed,
                         weighted=True if weighted is None else weighted)
        return predict_proba_nn(m, Xte_s)
    raise ValueError(name)


def _full_proba(p, classes):
    out = np.zeros((p.shape[0], N_CLS))
    out[:, np.asarray(classes, dtype=int)] = p
    return out


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def pooled_metrics(y, pred):
    """Metrics on pooled out-of-fold predictions (all classes always present in y)."""
    labels = list(range(N_CLS))
    p, r, f, s = precision_recall_fscore_support(y, pred, labels=labels, zero_division=0)
    yb, pb = (y > 0).astype(int), (pred > 0).astype(int)
    tp = int(((yb == 1) & (pb == 1)).sum()); fn = int(((yb == 1) & (pb == 0)).sum())
    fp = int(((yb == 0) & (pb == 1)).sum()); tn = int(((yb == 0) & (pb == 0)).sum())
    d = dict(
        Macro_F1=f.mean(), Macro_Precision=p.mean(), Macro_Recall=r.mean(),
        Accuracy=float((y == pred).mean()),
        Attack_F1=f1_score(yb, pb, zero_division=0),
        Attack_Recall=tp / max(tp + fn, 1), Benign_FPR=fp / max(fp + tn, 1),
        Youden_J=tp / max(tp + fn, 1) - fp / max(fp + tn, 1),
    )
    for c, name in enumerate(CIC_CLASSES):
        d[f"F1_{name}"] = f[c]
        d[f"Recall_{name}"] = r[c]
    return d


def fold_attack_f1(y, pred):
    return f1_score((y > 0).astype(int), (pred > 0).astype(int), zero_division=0)


def corrected_ttest(a, b, n_train, n_test):
    """Nadeau & Bengio (2003) corrected resampled t-test for repeated k-fold CV scores."""
    d = np.asarray(a) - np.asarray(b)
    k = len(d)
    var = d.var(ddof=1)
    if var == 0:  # identical difference in every fold: no variance, decide on the mean alone
        return (0.0, 1.0) if d.mean() == 0 else (math.copysign(math.inf, d.mean()), 0.0)
    t = d.mean() / math.sqrt((1.0 / k + n_test / n_train) * var)
    p = 2 * stats.t.sf(abs(t), df=k - 1)
    return t, p


def bootstrap_ci(y, pred, fn, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        vals.append(fn(y[idx], pred[idx]))
    return np.percentile(vals, [2.5, 97.5])


# ---------------------------------------------------------------------------
# CV runner
# ---------------------------------------------------------------------------
def run_cv(X, y, models, repeats, base_seed, groups=None, Xt_unl=None, feat_idx=None, weighted=None, tag=""):
    """Repeated stratified (optionally grouped) 5-fold CV. Returns pooled rows, fold rows, oof preds."""
    pooled_rows, fold_rows, oof_store = [], [], {}
    for r in range(repeats):
        seed = base_seed + r
        if groups is None:
            splitter = StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y)
        else:
            splitter = StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(X, y, groups)
        splits = list(splitter)
        for m in models:
            oof = np.zeros(len(y), dtype=int)
            oof_score = np.zeros(len(y))
            for k, (tr, te) in enumerate(splits):
                proba = build_and_predict(m, X[tr], y[tr], X[te], seed * 100 + k, Xt_unl=Xt_unl,
                                          feat_idx=feat_idx, weighted=weighted)
                oof[te] = proba.argmax(1)
                oof_score[te] = 1.0 - proba[:, 0]
                fold_rows.append(dict(Model=m, Repeat=r, Fold=k, Attack_F1=fold_attack_f1(y[te], oof[te]),
                                      n_train=len(tr), n_test=len(te)))
            pm = pooled_metrics(y, oof)
            try:
                pm["Attack_AUROC"] = roc_auc_score((y > 0).astype(int), oof_score)
            except ValueError:
                pm["Attack_AUROC"] = float("nan")
            pooled_rows.append(dict(Model=m, Repeat=r, **pm))
            oof_store[(m, r)] = oof
            print(f"  [{tag}] repeat {r} {m:15s} MacroF1={pm['Macro_F1']:.4f} AttackF1={pm['Attack_F1']:.4f} "
                  f"AttackRecall={pm['Attack_Recall']:.4f} FPR={pm['Benign_FPR']:.5f}", flush=True)
    return pd.DataFrame(pooled_rows), pd.DataFrame(fold_rows), oof_store


def summarize(pooled: pd.DataFrame, cols):
    g = pooled.groupby("Model", sort=False)
    out = pd.DataFrame({"Model": list(g.groups.keys())})
    for c in cols:
        out[f"{c}_Mean"] = g[c].mean().values
        out[f"{c}_Std"] = g[c].std(ddof=1).fillna(0).values
    return out


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--stage", choices=["all", "e1", "main"], default="all",
                    help="e1: protocol study only; main: E0 and E2-E6; all: everything")
    args = ap.parse_args()
    global STAGE
    STAGE = args.stage
    torch.set_num_threads(4 if STAGE != "all" else 8)
    if args.quick:
        CFG.update(epochs=3, repeats=1, raw_repeats=1, raw_subsample=5000, car_rows_per_file=20000,
                   xai_n_explain=10, xai_nsamples=50)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    sys.stdout = Tee(OUT_DIR / f"run_log_{STAGE}.txt")
    t_start = time.time()
    print("Config:", json.dumps(CFG))
    print("Python", platform.python_version(), "| torch", torch.__version__, "| CPU:", platform.processor())

    # ------------------------------------------------------------------ E0
    print("\n=== E0 Dataset audit ===")
    df_raw, df_dedup = load_ciciov2024()
    raw_sig = signature_ids(df_raw)
    rows = []
    for c, name in enumerate(CIC_CLASSES):
        m = df_raw["label_idx"].to_numpy() == c
        rows.append(dict(Dataset="CICIoV2024", Class=name, Raw_Frames=int(m.sum()),
                         Unique_Signatures=int((df_dedup["label_idx"] == c).sum()),
                         Unique_CAN_IDs=int(df_raw.loc[m, "id"].nunique())))
    # signatures shared between benign and an attack class
    sig_lbl = pd.DataFrame({"sig": raw_sig, "lbl": df_raw["label_idx"].to_numpy()}).drop_duplicates()
    multi_label_sigs = int((sig_lbl.groupby("sig")["lbl"].nunique() > 1).sum())

    car_raw, car_dedup = load_car_hacking(CFG["car_rows_per_file"])
    for atk in ["BENIGN", "DoS", "RPM", "Gear", "Fuzzy"]:
        m = car_raw["attack_type"] == atk
        rows.append(dict(Dataset="Car-Hacking", Class=atk, Raw_Frames=int(m.sum()),
                         Unique_Signatures=int((car_dedup["attack_type"] == atk).sum()),
                         Unique_CAN_IDs=int(car_raw.loc[m, "id"].nunique())))
    audit = pd.DataFrame(rows)
    audit["Reduction_Pct"] = 100 * (1 - audit["Unique_Signatures"] / audit["Raw_Frames"])
    for ds, dr, dd in [("CICIoV2024", df_raw, df_dedup), ("Car-Hacking", car_raw, car_dedup)]:
        audit = pd.concat([audit, pd.DataFrame([dict(Dataset=ds, Class="Total", Raw_Frames=len(dr),
                                                     Unique_Signatures=len(dd), Unique_CAN_IDs=dr["id"].nunique(),
                                                     Reduction_Pct=100 * (1 - len(dd) / len(dr)))])])
    audit.to_csv(OUT_DIR / "e0_dataset_audit.csv", index=False)
    print(audit.to_string(index=False))
    print(f"CICIoV2024 signatures carrying >1 label: {multi_label_sigs}")
    # which CAN IDs are used by attacks, and do benign frames use them too?
    id_rows = []
    for c, name in enumerate(CIC_CLASSES[1:], start=1):
        ids = sorted(df_raw.loc[df_raw["label_idx"] == c, "id"].unique().tolist())
        ben = int(df_raw.loc[(df_raw["label_idx"] == 0) & df_raw["id"].isin(ids)].shape[0])
        id_rows.append(dict(Class=name, Attack_CAN_IDs=" ".join(map(str, ids)), Benign_Frames_With_Same_IDs=ben))
    pd.DataFrame(id_rows).to_csv(OUT_DIR / "e0_attack_can_ids.csv", index=False)
    print(pd.DataFrame(id_rows).to_string(index=False))
    data_hash = hashlib.sha256(pd.util.hash_pandas_object(df_raw, index=False).values.tobytes()).hexdigest()[:16]
    print("CICIoV2024 raw data hash:", data_hash)

    X_dd = frame_features(df_dedup)
    y_dd = df_dedup["label_idx"].to_numpy()
    X_car = frame_features(car_dedup)
    y_car = car_dedup["label_idx"].to_numpy()

    # Hyundai: disjoint unlabeled adaptation half and labeled evaluation half (labels never used for adaptation)
    rng = np.random.default_rng(2024)
    perm = rng.permutation(len(X_car))
    kia_adapt, kia_eval = perm[: len(perm) // 2], perm[len(perm) // 2:]

    proto = None
    if STAGE in ("all", "e1"):
        # ------------------------------------------------------------------ E1
        print("\n=== E1 Evaluation-protocol study (identical settings) ===")
        rng = np.random.default_rng(0)
        # stratified subsample of raw frames
        sub_idx = np.concatenate([
            rng.choice(np.where(df_raw["label_idx"].to_numpy() == c)[0],
                       size=max(1, int(round(CFG["raw_subsample"] * np.mean(df_raw["label_idx"].to_numpy() == c)))),
                       replace=False)
            for c in range(N_CLS)])
        df_sub = df_raw.iloc[sub_idx].reset_index(drop=True)
        X_sub, y_sub = frame_features(df_sub), df_sub["label_idx"].to_numpy()
        g_sub = pd.factorize(signature_ids(df_sub))[0]
        proto_models = ["Signature-Lookup", "ID-Lookup", "RandomForest", "XGBoost", "BSAN"]
        p1, _, _ = run_cv(X_sub, y_sub, proto_models, CFG["raw_repeats"], 100, tag="P1 random-frame")
        p2, _, _ = run_cv(X_sub, y_sub, proto_models, CFG["raw_repeats"], 100, groups=g_sub, tag="P2 grouped")
        p3, _, _ = run_cv(X_dd, y_dd, proto_models, CFG["raw_repeats"], 100, tag="P3 dedup")
        proto = []
        for name, df_p in [("P1 Random frame split (raw)", p1), ("P2 Signature-grouped split (raw)", p2),
                           ("P3 Deduplicated CV (CAD)", p3)]:
            s = summarize(df_p, ["Macro_F1", "Attack_F1", "Attack_Recall", "Benign_FPR"])
            s.insert(0, "Protocol", name)
            proto.append(s)
        proto = pd.concat(proto)
        proto.to_csv(OUT_DIR / "e1_protocol_comparison.csv", index=False)
        print(proto.to_string(index=False))
        # how many test frames in P1 have their exact signature in training?
        sig_sub = signature_ids(df_sub)
        overlaps = []
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=100).split(X_sub, y_sub):
            s_tr = set(sig_sub[tr])
            overlaps.append(np.mean([s in s_tr for s in sig_sub[te]]))
        print(f"P1: share of test frames whose exact signature occurs in training = {np.mean(overlaps):.4f}")
        with open(OUT_DIR / "e1_overlap.json", "w") as f:
            json.dump({"p1_test_frames_with_signature_in_train": float(np.mean(overlaps)),
                       "raw_subsample_size": int(len(df_sub))}, f, indent=2)

    if STAGE == "e1":
        make_figures(audit, proto, None, None, y_dd, None, None, None, None)
        print(f"\nStage e1 runtime: {(time.time() - t_start) / 60:.1f} min")
        return

    # ------------------------------------------------------------------ E2
    print("\n=== E2 Model comparison under P3 (repeated stratified 5-fold, deduplicated) ===")
    models = ["Signature-Lookup", "ID-Lookup", "RandomForest", "XGBoost", "MLP", "1D-CNN", "LSTM", "Self-Attention", "BSAN", "GRL-BSAN"]
    e2_pooled, e2_folds, e2_oof = run_cv(X_dd, y_dd, models, CFG["repeats"], 1000,
                                         Xt_unl=X_car[kia_adapt], tag="E2")
    cols = ["Macro_F1", "Macro_Precision", "Macro_Recall", "Attack_F1", "Attack_Recall", "Benign_FPR",
            "Youden_J", "Attack_AUROC"] + [f"Recall_{c}" for c in CIC_CLASSES]
    e2 = summarize(e2_pooled, cols)
    e2.to_csv(OUT_DIR / "e2_model_comparison.csv", index=False)
    e2_pooled.to_csv(OUT_DIR / "e2_pooled_per_repeat.csv", index=False)
    e2_folds.to_csv(OUT_DIR / "e2_fold_scores.csv", index=False)
    print(e2[["Model", "Macro_F1_Mean", "Macro_F1_Std", "Attack_F1_Mean", "Attack_Recall_Mean",
              "Benign_FPR_Mean"]].to_string(index=False))

    # significance: BSAN vs each other model, fold-level attack F1
    n_tr = int(e2_folds["n_train"].mean()); n_te = int(e2_folds["n_test"].mean())
    sig_rows = []
    ref = e2_folds[e2_folds["Model"] == "BSAN"].sort_values(["Repeat", "Fold"])["Attack_F1"].to_numpy()
    for m in models:
        if m == "BSAN":
            continue
        other = e2_folds[e2_folds["Model"] == m].sort_values(["Repeat", "Fold"])["Attack_F1"].to_numpy()
        t, p = corrected_ttest(ref, other, n_tr, n_te)
        try:
            w_p = stats.wilcoxon(ref, other).pvalue
        except ValueError:
            w_p = 1.0
        sig_rows.append(dict(Comparison=f"BSAN vs {m}", Mean_Diff_Attack_F1=float(np.mean(ref - other)),
                             Corrected_t=t, Corrected_p=p, Wilcoxon_p=w_p, n_folds=len(ref)))
    sig = pd.DataFrame(sig_rows)
    sig.to_csv(OUT_DIR / "e2_significance.csv", index=False)
    print(sig.to_string(index=False))

    # bootstrap CI for BSAN pooled macro-F1 (repeat 0) and confusion matrix pooled over repeats
    ci_rows = []
    for m in models:
        oof = e2_oof[(m, 0)]
        lo, hi = bootstrap_ci(y_dd, oof, lambda a, b: f1_score(a, b, labels=list(range(N_CLS)), average="macro",
                                                                zero_division=0))
        ci_rows.append(dict(Model=m, Macro_F1_Repeat0=f1_score(y_dd, oof, labels=list(range(N_CLS)),
                                                               average="macro", zero_division=0),
                            CI95_Low=lo, CI95_High=hi))
    pd.DataFrame(ci_rows).to_csv(OUT_DIR / "e2_bootstrap_ci.csv", index=False)
    cm = sum(confusion_matrix(y_dd, e2_oof[("BSAN", r)], labels=list(range(N_CLS))) for r in range(CFG["repeats"]))
    pd.DataFrame(cm, index=CIC_CLASSES, columns=CIC_CLASSES).to_csv(OUT_DIR / "e2_bsan_confusion_summed.csv")

    # ------------------------------------------------------------------ E3
    print("\n=== E3 Ablation under P3 ===")
    abl_cfgs = [
        ("Bytes only", IDX_BYTES, True),
        ("Bytes + ID", IDX_ID + IDX_BYTES, True),
        ("Bytes + statistics", IDX_BYTES + IDX_STATS, True),
        ("Full (ID + bytes + statistics)", IDX_ID + IDX_BYTES + IDX_STATS, True),
        ("Full, unweighted loss", IDX_ID + IDX_BYTES + IDX_STATS, False),
    ]
    abl = []
    for name, idx, w in abl_cfgs:
        pooled, _, _ = run_cv(X_dd, y_dd, ["BSAN"], CFG["repeats"], 1000, feat_idx=idx, weighted=w, tag=name)
        s = summarize(pooled, ["Macro_F1", "Attack_F1", "Attack_Recall", "Benign_FPR"])
        s["Model"] = name
        abl.append(s)
    abl = pd.concat(abl).rename(columns={"Model": "Configuration"})
    abl.to_csv(OUT_DIR / "e3_ablation.csv", index=False)
    print(abl.to_string(index=False))

    # ------------------------------------------------------------------ E4
    print("\n=== E4 Cross-vehicle transfer Ford (CICIoV2024) -> Hyundai (Car-Hacking) ===")
    Xk_a, Xk_e, yk_e = X_car[kia_adapt], X_car[kia_eval], y_car[kia_eval]
    yk_a = y_car[kia_adapt]
    atk_e = car_dedup["attack_type"].to_numpy()[kia_eval]
    atk_all = car_dedup["attack_type"].to_numpy()
    fixed_sig_idx = np.where(np.isin(atk_all, ["DoS", "RPM", "Gear"]))[0]  # one injected signature each
    eval_counts = pd.Series(atk_e).value_counts().to_dict()
    print("Hyundai evaluation half composition:", eval_counts)
    with open(OUT_DIR / "e4_hyundai_split.json", "w") as f:
        json.dump({"adapt_size": int(len(kia_adapt)), "eval_size": int(len(kia_eval)),
                   "eval_composition": {k: int(v) for k, v in eval_counts.items()}}, f, indent=2)
    strategies = [
        ("BSAN (with CAN ID)", IDX_ID + IDX_BYTES + IDX_STATS, False),
        ("BSAN (no CAN ID)", IDX_BYTES + IDX_STATS, False),
        ("GRL-BSAN (with CAN ID)", IDX_ID + IDX_BYTES + IDX_STATS, True),
        ("GRL-BSAN (no CAN ID)", IDX_BYTES + IDX_STATS, True),
    ]
    e4_rows, xai_models, grl_hist = [], {}, None
    for r in range(CFG["repeats"]):
        seed = 5000 + r
        for name, idx, use_grl in strategies:
            sc_s = StandardScaler().fit(X_dd[:, idx])
            sc_t = StandardScaler().fit(Xk_a[:, idx])  # target scaler: unlabeled adaptation half only
            Xs = sc_s.transform(X_dd[:, idx]).astype(np.float32)
            Xa = sc_t.transform(Xk_a[:, idx]).astype(np.float32)
            Xe = sc_t.transform(Xk_e[:, idx]).astype(np.float32)
            m = BSAN(len(idx), N_CLS, CFG["d_model"], CFG["n_heads"], CFG["n_layers"], CFG["dropout"])
            if use_grl:
                m, h = train_grl(m, Xs, y_dd, Xa, N_CLS, seed, log=(r == 0 and "with" in name))
                if h:
                    grl_hist = h
            else:
                m = train_nn(m, Xs, y_dd, N_CLS, True, seed)
            pr = predict_proba_nn(m, Xe)
            score, pred = 1 - pr[:, 0], (pr.argmax(1) > 0).astype(int)
            row = dict(Strategy=name, Repeat=r,
                       Hyundai_All_F1=f1_score(yk_e, pred, zero_division=0),
                       Hyundai_All_AUROC=roc_auc_score(yk_e, score),
                       Hyundai_All_Recall=pred[yk_e == 1].mean(), Hyundai_FPR=pred[yk_e == 0].mean(),
                       Hyundai_Fuzzy_Recall=pred[atk_e == "Fuzzy"].mean(),
                       Fixed_Injections_Flagged_of_3=int((predict_proba_nn(m, sc_t.transform(
                           X_car[fixed_sig_idx][:, idx]).astype(np.float32)).argmax(1) > 0).sum()))
            e4_rows.append(row)
            if r == 0:
                xai_models[name] = (m, idx, sc_s, sc_t)
            print(f"  repeat {r} {name:24s} F1={row['Hyundai_All_F1']:.4f} AUROC={row['Hyundai_All_AUROC']:.4f} "
                  f"Recall={row['Hyundai_All_Recall']:.4f} FPR={row['Hyundai_FPR']:.4f}", flush=True)
    # reference points: trivial all-attack predictor and an in-domain supervised upper bound
    triv = np.ones_like(yk_e)
    e4_rows.append(dict(Strategy="Reference: predict all frames as attack", Repeat=0,
                        Hyundai_All_F1=f1_score(yk_e, triv), Hyundai_All_AUROC=0.5, Hyundai_All_Recall=1.0, Hyundai_FPR=1.0,
                        Hyundai_Fuzzy_Recall=1.0, Fixed_Injections_Flagged_of_3=3))
    for r in range(CFG["repeats"]):
        idx = IDX_ID + IDX_BYTES + IDX_STATS
        sc = StandardScaler().fit(Xk_a[:, idx])
        m = train_nn(BSAN(len(idx), 2, CFG["d_model"], CFG["n_heads"], CFG["n_layers"], CFG["dropout"]),
                     sc.transform(Xk_a[:, idx]).astype(np.float32), yk_a, 2, True, 7000 + r)
        pr = predict_proba_nn(m, sc.transform(Xk_e[:, idx]).astype(np.float32))
        pred = pr.argmax(1)
        e4_rows.append(dict(Strategy="Reference: BSAN trained on labeled Hyundai (upper bound)", Repeat=r,
                            Hyundai_All_F1=f1_score(yk_e, pred), Hyundai_All_AUROC=roc_auc_score(yk_e, pr[:, 1]),
                            Hyundai_All_Recall=pred[yk_e == 1].mean(), Hyundai_FPR=pred[yk_e == 0].mean(),
                            Hyundai_Fuzzy_Recall=pred[atk_e == "Fuzzy"].mean(),
                            Fixed_Injections_Flagged_of_3=int((predict_proba_nn(m, sc.transform(
                                X_car[fixed_sig_idx][:, idx]).astype(np.float32)).argmax(1) == 1).sum())))
    e4_all = pd.DataFrame(e4_rows)
    e4_all.to_csv(OUT_DIR / "e4_cross_vehicle_per_repeat.csv", index=False)
    e4 = e4_all.groupby("Strategy", sort=False).agg(["mean", "std"]).drop(columns="Repeat")
    e4.columns = [f"{a}_{b}" for a, b in e4.columns]
    e4 = e4.reset_index()
    e4.to_csv(OUT_DIR / "e4_cross_vehicle.csv", index=False)
    print(e4.to_string(index=False))
    # paired tests GRL vs non-GRL (AUROC, F1) across repeats
    sig4 = []
    for a, b in [("GRL-BSAN (with CAN ID)", "BSAN (with CAN ID)"), ("GRL-BSAN (no CAN ID)", "BSAN (no CAN ID)")]:
        for metric in ["Hyundai_All_F1", "Hyundai_All_AUROC"]:
            va = e4_all[e4_all.Strategy == a].sort_values("Repeat")[metric].to_numpy()
            vb = e4_all[e4_all.Strategy == b].sort_values("Repeat")[metric].to_numpy()
            t, p = stats.ttest_rel(va, vb) if len(va) > 1 else (float("nan"), float("nan"))
            sig4.append(dict(Comparison=f"{a} vs {b}", Metric=metric, Mean_Diff=float(np.mean(va - vb)),
                             Paired_t=t, p=p, n=len(va)))
    pd.DataFrame(sig4).to_csv(OUT_DIR / "e4_significance.csv", index=False)
    print(pd.DataFrame(sig4).to_string(index=False))
    if grl_hist:
        pd.DataFrame(grl_hist).to_csv(OUT_DIR / "e4_grl_training_history.csv", index=False)

    # ------------------------------------------------------------------ E5
    print("\n=== E5 Explainability and cross-domain attribution consistency ===")
    rng = np.random.default_rng(11)
    src_atk = np.where(y_dd > 0)[0]
    src_ben = rng.choice(np.where(y_dd == 0)[0], CFG["xai_n_explain"] - min(len(src_atk), CFG["xai_n_explain"] // 2),
                         replace=False)
    src_idx = np.concatenate([src_atk[: CFG["xai_n_explain"] // 2], src_ben])
    tgt_atk = rng.choice(np.where(yk_e == 1)[0], CFG["xai_n_explain"] // 2, replace=False)
    tgt_ben = rng.choice(np.where(yk_e == 0)[0], CFG["xai_n_explain"] // 2, replace=False)
    tgt_idx = np.concatenate([tgt_atk, tgt_ben])
    K = CFG["k_top"]
    xai_rows, shap_store = [], {}
    for name in ["BSAN (with CAN ID)", "GRL-BSAN (with CAN ID)", "BSAN (no CAN ID)", "GRL-BSAN (no CAN ID)"]:
        m, idx, sc_s, sc_t = xai_models[name]
        fnames = [FEATURE_NAMES[i] for i in idx]

        def attack_score(x, m=m):
            return 1.0 - predict_proba_nn(m, x.astype(np.float32))[:, 0]

        Xs = sc_s.transform(X_dd[:, idx]).astype(np.float32)
        Xe = sc_t.transform(Xk_e[:, idx]).astype(np.float32)
        bg = shap.kmeans(Xs, 20)
        ex = shap.KernelExplainer(attack_score, bg)
        sv_s = np.abs(ex.shap_values(Xs[src_idx], nsamples=CFG["xai_nsamples"], silent=True)).mean(0)
        ex_t = shap.KernelExplainer(attack_score, shap.kmeans(sc_t.transform(Xk_a[:, idx]).astype(np.float32), 20))
        sv_t = np.abs(ex_t.shap_values(Xe[tgt_idx], nsamples=CFG["xai_nsamples"], silent=True)).mean(0)
        top_s, top_t = set(np.argsort(sv_s)[-K:]), set(np.argsort(sv_t)[-K:])
        ov = len(top_s & top_t)
        nF = len(idx)
        # exact chance level: overlap ~ Hypergeometric(N=nF, K, n=K)
        null_mean = K * K / nF / K
        p_hyper = stats.hypergeom.sf(ov - 1, nF, K, K)
        rho, rho_p = stats.spearmanr(sv_s, sv_t)
        # LIME vs SHAP local agreement on source attack instances
        lime_ex = LimeTabularExplainer(Xs, feature_names=fnames, class_names=["Benign", "Attack"],
                                       discretize_continuous=False, random_state=0)
        agree = []
        local_ex = shap.KernelExplainer(attack_score, bg)
        for i in src_atk[:10]:
            e = lime_ex.explain_instance(Xs[i], lambda x: np.column_stack([1 - attack_score(x), attack_score(x)]),
                                         num_features=K, num_samples=1000, labels=(1,))
            lime_top = {j for j, _ in e.as_map()[1]}
            sv_i = np.abs(local_ex.shap_values(Xs[i:i + 1], nsamples=CFG["xai_nsamples"], silent=True))[0]
            agree.append(len(lime_top & set(np.argsort(sv_i)[-K:])) / K)
        xai_rows.append(dict(Model=name, n_features=nF, K=K, X_cs=ov / K, X_cs_chance=null_mean,
                             p_value_vs_chance=p_hyper, Spearman_rho=rho, Spearman_p=rho_p,
                             Source_TopK=", ".join(fnames[j] for j in sorted(top_s, key=lambda j: -sv_s[j])),
                             Target_TopK=", ".join(fnames[j] for j in sorted(top_t, key=lambda j: -sv_t[j])),
                             LIME_SHAP_TopK_Agreement=float(np.mean(agree))))
        shap_store[name] = (fnames, sv_s, sv_t)
        print(xai_rows[-1], flush=True)
    xai_df = pd.DataFrame(xai_rows)
    xai_df.to_csv(OUT_DIR / "e5_xai_consistency.csv", index=False)

    # attention of [CLS] over feature tokens, per class (BSAN with ID, Ford)
    m, idx, sc_s, _ = xai_models["BSAN (with CAN ID)"]
    with torch.no_grad():
        _, w = m.encode(torch.tensor(sc_s.transform(X_dd[:, idx]).astype(np.float32)), need_weights=True)
    cls_attn = w[:, 0, 1:].numpy()
    attn_df = pd.DataFrame([cls_attn[y_dd == c].mean(0) for c in range(N_CLS)], index=CIC_CLASSES,
                           columns=[FEATURE_NAMES[i] for i in idx])
    attn_df.to_csv(OUT_DIR / "e5_cls_attention_by_class.csv")

    # ------------------------------------------------------------------ E6
    print("\n=== E6 Efficiency (CPU) ===")
    m = xai_models["GRL-BSAN (with CAN ID)"][0]
    n_params = sum(p.numel() for n, p in m.named_parameters() if not n.startswith("dom"))
    torch.set_num_threads(1)
    x1 = torch.randn(1, N_FEAT)
    xb = torch.randn(1024, N_FEAT)
    with torch.no_grad():
        for _ in range(50):
            m.encode(x1)
        t1 = []
        for _ in range(1000):
            t0 = time.perf_counter(); m.head(m.encode(x1)); t1.append(time.perf_counter() - t0)
        tb = []
        for _ in range(20):
            t0 = time.perf_counter(); m.head(m.encode(xb)); tb.append(time.perf_counter() - t0)
    torch.set_num_threads(4)
    eff = dict(Inference_Parameters=int(n_params), FP32_Size_KB=n_params * 4 / 1024,
               Single_Frame_Latency_ms_median=1000 * float(np.median(t1)),
               Single_Frame_Latency_ms_p99=1000 * float(np.percentile(t1, 99)),
               Batched_Throughput_frames_per_s=1024 / float(np.median(tb)),
               Threads=1, CPU=platform.processor())
    with open(OUT_DIR / "e6_efficiency.json", "w") as f:
        json.dump(eff, f, indent=2)
    print(eff)

    # ------------------------------------------------------------------ Figures
    make_figures(audit, proto, e2, e2_oof, y_dd, e4, shap_store, attn_df, grl_hist)
    print(f"\nTotal runtime: {(time.time() - t_start) / 60:.1f} min. Results in {OUT_DIR}")


def make_figures(audit, proto, e2, e2_oof, y_dd, e4, shap_store, attn_df, grl_hist):
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    blue, orange, grey = "#2a6fdb", "#e8833a", "#9aa3ad"

    # Fig 1 dataset reduction (log scale)
    a = audit[(audit.Dataset == "CICIoV2024") & (audit.Class != "Total")]
    fig, ax = plt.subplots(figsize=(7, 3.6))
    x = np.arange(len(a))
    ax.bar(x - 0.2, a.Raw_Frames, 0.4, label="Raw frames", color=grey)
    ax.bar(x + 0.2, a.Unique_Signatures, 0.4, label="Unique signatures (ID + payload)", color=blue)
    for i, v in enumerate(a.Unique_Signatures):
        ax.text(i + 0.2, v * 1.3, str(v), ha="center", fontsize=8)
    ax.set_yscale("log"); ax.set_xticks(x); ax.set_xticklabels(a.Class, rotation=15)
    ax.set_ylabel("Count (log scale)"); ax.legend(frameon=False)
    ax.set_title("CICIoV2024: raw frames vs. unique signatures per class")
    fig.tight_layout(); fig.savefig(FIG_DIR / "fig_dataset_reduction.png", dpi=300); plt.close(fig)

    # Fig 2 protocol comparison
    if proto is not None:
        _fig_protocol(proto, grey, orange, blue)
    if e2 is not None:
        _fig_rest(e2, e2_oof, y_dd, e4, shap_store, attn_df, grl_hist, grey, orange, blue)


def _fig_protocol(proto, grey, orange, blue):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
    protos = proto.Protocol.unique()
    models = proto.Model.unique()
    cols = ["#c9ced4", "#7d8792", "#5aa36f", orange, blue]
    wd = 0.8 / len(models)
    for ax, metric in zip(axes, ["Macro_F1", "Attack_F1"]):
        for j, mdl in enumerate(models):
            d = proto[proto.Model == mdl]
            ax.bar(np.arange(len(protos)) + (j - (len(models) - 1) / 2) * wd, d[f"{metric}_Mean"], wd,
                   yerr=d[f"{metric}_Std"], capsize=3, label=mdl, color=cols[j])
        ax.set_xticks(range(len(protos))); ax.set_xticklabels(["P1 random\n(raw)", "P2 grouped\n(raw)", "P3 dedup\n(CAD)"])
        ax.set_title(metric.replace("_", " ")); ax.set_ylim(0, 1.05)
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(FIG_DIR / "fig_protocol_comparison.png", dpi=300); plt.close(fig)


def _fig_rest(e2, e2_oof, y_dd, e4, shap_store, attn_df, grl_hist, grey, orange, blue):
    # Fig 3 model comparison
    d = e2.sort_values("Macro_F1_Mean")
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.barh(d.Model, d.Macro_F1_Mean, xerr=d.Macro_F1_Std, color=[blue if "BSAN" in m else grey for m in d.Model],
            capsize=3)
    ax.set_xlabel("Pooled macro-F1 (mean ± sd over repeats)"); ax.set_xlim(0, 1)
    ax.set_title("Deduplicated CICIoV2024, repeated stratified 5-fold CV")
    fig.tight_layout(); fig.savefig(FIG_DIR / "fig_model_comparison.png", dpi=300); plt.close(fig)

    # Fig 4 confusion matrix
    cm = sum(confusion_matrix(y_dd, e2_oof[k], labels=list(range(N_CLS))) for k in e2_oof if k[0] == "BSAN")
    cmn = cm / cm.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(5.6, 4.6))
    im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    for i in range(N_CLS):
        for j in range(N_CLS):
            ax.text(j, i, f"{cmn[i, j]:.2f}\n({cm[i, j]})", ha="center", va="center", fontsize=7,
                    color="white" if cmn[i, j] > 0.6 else "black")
    ax.set_xticks(range(N_CLS)); ax.set_yticks(range(N_CLS))
    ax.set_xticklabels(CIC_CLASSES, rotation=35, ha="right", fontsize=8); ax.set_yticklabels(CIC_CLASSES, fontsize=8)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); fig.colorbar(im, fraction=0.046)
    ax.set_title("BSAN, out-of-fold predictions summed over repeats", fontsize=9)
    fig.tight_layout(); fig.savefig(FIG_DIR / "fig_bsan_confusion.png", dpi=300); plt.close(fig)

    # Fig 5 cross-vehicle
    d = e4
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
    for ax, metric in zip(axes, ["Hyundai_All_F1", "Hyundai_All_AUROC"]):
        ax.barh(d.Strategy, d[f"{metric}_mean"], xerr=d[f"{metric}_std"].fillna(0), capsize=3,
                color=[blue if "GRL" in s else (grey if "Reference" in s else orange) for s in d.Strategy])
        ax.set_xlim(0, 1); ax.set_title(metric.replace("_", " "))
    axes[1].set_yticklabels([])
    fig.tight_layout(); fig.savefig(FIG_DIR / "fig_cross_vehicle.png", dpi=300); plt.close(fig)

    # Fig 6 SHAP source vs target
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=False)
    for ax, name in zip(axes, ["BSAN (with CAN ID)", "GRL-BSAN (with CAN ID)"]):
        fn, s, t = shap_store[name]
        x = np.arange(len(fn))
        ax.bar(x - 0.2, s / s.sum(), 0.4, label="Ford (source)", color=orange)
        ax.bar(x + 0.2, t / t.sum(), 0.4, label="Hyundai (target)", color=blue)
        ax.set_xticks(x); ax.set_xticklabels(fn, rotation=60, fontsize=8); ax.set_title(name)
        ax.set_ylabel("Normalised mean |SHAP|")
    axes[0].legend(frameon=False)
    fig.tight_layout(); fig.savefig(FIG_DIR / "fig_shap_source_target.png", dpi=300); plt.close(fig)

    # Fig 7 attention
    fig, ax = plt.subplots(figsize=(8, 3.4))
    im = ax.imshow(attn_df.values, cmap="viridis", aspect="auto")
    ax.set_xticks(range(attn_df.shape[1])); ax.set_xticklabels(attn_df.columns, rotation=45, fontsize=8)
    ax.set_yticks(range(N_CLS)); ax.set_yticklabels(attn_df.index, fontsize=8)
    fig.colorbar(im, fraction=0.03); ax.set_title("Mean [CLS] attention over feature tokens (last layer)")
    fig.tight_layout(); fig.savefig(FIG_DIR / "fig_cls_attention.png", dpi=300); plt.close(fig)

    # Fig 8 GRL dynamics
    if grl_hist:
        h = pd.DataFrame(grl_hist)
        fig, ax1 = plt.subplots(figsize=(7, 3.6))
        ax1.plot(h.epoch, h.cls_loss, "-o", ms=3, color=blue, label="Classification loss")
        ax1.plot(h.epoch, h.dom_loss, "--s", ms=3, color=orange, label="Domain loss")
        ax1.set_xlabel("Epoch"); ax1.set_ylabel("Loss")
        ax2 = ax1.twinx()
        ax2.plot(h.epoch, h.dom_acc, ":", color="k", label="Domain discriminator accuracy")
        ax2.plot(h.epoch, h.grl_lambda, "-", color=grey, label="GRL λ")
        ax2.set_ylim(0, 1.05)
        l1, n1 = ax1.get_legend_handles_labels(); l2, n2 = ax2.get_legend_handles_labels()
        ax1.legend(l1 + l2, n1 + n2, frameon=False, fontsize=8, loc="center right")
        ax1.set_title("GRL-BSAN training (Ford source, unlabeled Hyundai target)")
        fig.tight_layout(); fig.savefig(FIG_DIR / "fig_grl_training.png", dpi=300); plt.close(fig)


if __name__ == "__main__":
    main()
