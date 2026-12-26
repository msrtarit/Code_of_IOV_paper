"""
Unified, Reproducible GRL-BSAN Pipeline for IoV CAN-Bus Intrusion Detection.

Implements:
1. Combined-Attribute Deduplication (CAD) with label-transition preservation on CICIoV2024 (Ford) and Car-Hacking (Kia).
2. Information-theoretic & temporal feature synthesis (Shannon entropy, payload variance, mean, num_zeros, L1 gradient) + L=5 sliding windows.
3. 5-fold Stratified Cross-Validation comparing RF, XGBoost, 1D-CNN, LSTM, Standard Self-Attention, and GRL-BSAN (Cost-Sensitive Balanced Self-Attention + Gradient Reversal Layer).
4. Feature ablation study across 5 folds.
5. Cross-vehicle generalization (Ford -> Kia) with explicit binary & shared-class alignment.
6. Real SHAP & LIME explainability + XAI Consistency Score (X_cs) across domains.
"""

import json
import math
import os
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
from lime.lime_tabular import LimeTabularExplainer
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from sklearn.preprocessing import RobustScaler, label_binarize
from torch.autograd import Function
from torch.utils.data import DataLoader, TensorDataset
import xgboost as xgb

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BASE_DIR = Path(__file__).resolve().parent
DATA_ROOT = BASE_DIR / "dataset"
OUT_DIR = BASE_DIR / "results"
FIG_DIR = OUT_DIR / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

WINDOW_LEN = 5
BATCH_SIZE = 64
EPOCHS = 35

CIC_CLASSES = [
    "BENIGN",
    "DoS",
    "GAS",
    "RPM",
    "SPEED",
    "STEERING_WHEEL",
]

FEATURE_NAMES = [
    "ID_norm",
    "D0", "D1", "D2", "D3", "D4", "D5", "D6", "D7",
    "Entropy",
    "Variance",
    "Mean",
    "NumZeros",
    "Gradient",
]


# ---------------------------------------------------------------------------
# 1. Data Ingestion & Combined-Attribute Deduplication (CAD)
# ---------------------------------------------------------------------------
def cad_deduplicate(df: pd.DataFrame, id_col: str = "id", byte_cols=None, label_col: str = "label_idx"):
    """
    Combined-Attribute Deduplication (CAD) preserving label transitions.
    Retains a frame if (ID, D0..D7) has not been seen before OR its label differs
    from the most recently seen label for that (ID, D0..D7) key.
    """
    if byte_cols is None:
        byte_cols = [f"d{i}" for i in range(8)]

    state_map = {}
    keep_indices = []

    ids = df[id_col].to_numpy()
    bytes_arr = df[byte_cols].to_numpy()
    labels = df[label_col].to_numpy()

    for idx in range(len(df)):
        key = (int(ids[idx]), *bytes_arr[idx].tolist())
        lbl = int(labels[idx])
        if key not in state_map or state_map[key] != lbl:
            keep_indices.append(idx)
            state_map[key] = lbl

    return df.iloc[keep_indices].reset_index(drop=True)


def load_ciciov2024():
    """Load all 6 CICIoV2024 decimal CSVs and compute raw vs CAD stats."""
    base_dir = DATA_ROOT / "CICIoV2024" / "decimal"
    file_map = {
        "BENIGN": ("decimal_benign.csv", 0),
        "DoS": ("decimal_DoS.csv", 1),
        "GAS": ("decimal_spoofing-GAS.csv", 2),
        "RPM": ("decimal_spoofing-RPM.csv", 3),
        "SPEED": ("decimal_spoofing-SPEED.csv", 4),
        "STEERING_WHEEL": ("decimal_spoofing-STEERING_WHEEL.csv", 5),
    }

    dfs = []
    raw_counts = {}
    for cls_name, (fname, cls_idx) in file_map.items():
        path = base_dir / fname
        df = pd.read_csv(path)
        df.columns = df.columns.str.strip()
        df = df.rename(
            columns={
                "ID": "id",
                "DATA_0": "d0",
                "DATA_1": "d1",
                "DATA_2": "d2",
                "DATA_3": "d3",
                "DATA_4": "d4",
                "DATA_5": "d5",
                "DATA_6": "d6",
                "DATA_7": "d7",
            }
        )
        cols = ["id"] + [f"d{i}" for i in range(8)]
        df = df[cols].copy()
        for c in cols:
            df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0).astype(np.int32)
        df["label_idx"] = cls_idx
        df["class_name"] = cls_name
        raw_counts[cls_name] = len(df)
        dfs.append(df)

    df_raw = pd.concat(dfs, ignore_index=True)
    df_dedup = cad_deduplicate(df_raw)

    stats_rows = []
    for cls_name, (_, cls_idx) in file_map.items():
        r_cnt = raw_counts[cls_name]
        d_cnt = int((df_dedup["label_idx"] == cls_idx).sum())
        red = 100.0 * (1.0 - d_cnt / max(r_cnt, 1))
        stats_rows.append(
            {
                "Class": cls_name,
                "Raw_Samples": r_cnt,
                "Deduplicated_Samples": d_cnt,
                "Reduction_Rate_Pct": round(red, 2),
            }
        )
    stats_rows.append(
        {
            "Class": "Total",
            "Raw_Samples": len(df_raw),
            "Deduplicated_Samples": len(df_dedup),
            "Reduction_Rate_Pct": round(100.0 * (1.0 - len(df_dedup) / len(df_raw)), 2),
        }
    )
    stats_df = pd.DataFrame(stats_rows)
    stats_df.to_csv(OUT_DIR / "dataset_stats.csv", index=False)
    print("\n=== CICIoV2024 CAD Deduplication Stats ===")
    print(stats_df.to_string(index=False))
    return df_raw, df_dedup


def _safe_hex(x):
    try:
        return int(str(x).strip(), 16)
    except Exception:
        return 0


def load_car_hacking(max_rows_per_file: int = 120000):
    """
    Load Car-Hacking (Kia Soul) dataset using actual T (attack) / R (benign) flags.
    Returns deduplicated DataFrame with binary label (0=Benign, 1=Attack) and attack_type.
    """
    base = DATA_ROOT / "Car-Hacking_Dataset"
    files = [
        ("DoS_dataset.csv", "DoS"),
        ("RPM_dataset.csv", "RPM"),
        ("gear_dataset.csv", "Gear"),
        ("Fuzzy_dataset.csv", "Fuzzy"),
    ]
    dfs = []
    for fname, atk_name in files:
        path = base / fname
        if not path.exists():
            continue
        df_a = pd.read_csv(path, header=None, nrows=max_rows_per_file)
        # Keep valid 8-byte frames where col 11 is 'T' or 'R'
        df_a = df_a[df_a[2].astype(str).str.strip() == "8"].copy()
        flag = df_a[11].astype(str).str.strip()
        df_a = df_a[flag.isin(["T", "R"])].copy()
        out = pd.DataFrame()
        out["id"] = df_a[1].apply(_safe_hex).astype(np.int32)
        for i in range(8):
            out[f"d{i}"] = df_a[3 + i].apply(_safe_hex).astype(np.int32)
        out["label_idx"] = (flag == "T").astype(np.int32)
        out["attack_type"] = np.where(out["label_idx"] == 1, atk_name, "BENIGN")
        dfs.append(out)

    df_car_raw = pd.concat(dfs, ignore_index=True)
    df_car_dedup = cad_deduplicate(df_car_raw)
    print(
        f"\n=== Car-Hacking (Kia) Stats ===\nRaw: {len(df_car_raw):,} | "
        f"CAD Dedup: {len(df_car_dedup):,} | "
        f"Benign: {(df_car_dedup['label_idx']==0).sum():,} | "
        f"Attack: {(df_car_dedup['label_idx']==1).sum():,}"
    )
    return df_car_dedup


# ---------------------------------------------------------------------------
# 2. Feature Engineering & Sliding Window Creation
# ---------------------------------------------------------------------------
def compute_frame_features(df: pd.DataFrame) -> np.ndarray:
    """Compute 14 per-frame features: ID_norm, D0..D7, Entropy, Variance, Mean, NumZeros, Gradient."""
    byte_cols = [f"d{i}" for i in range(8)]
    bytes_mat = df[byte_cols].to_numpy(dtype=np.float32)
    ids_norm = (df["id"].to_numpy(dtype=np.float32) / 2047.0).reshape(-1, 1)

    # Shannon entropy per 8-byte packet
    ent = np.zeros(len(df), dtype=np.float32)
    for idx in range(len(df)):
        vals = bytes_mat[idx]
        _, counts = np.unique(vals, return_counts=True)
        probs = counts / 8.0
        ent[idx] = -np.sum(probs * np.log2(probs + 1e-12))

    var = np.var(bytes_mat, axis=1).astype(np.float32)
    mean = np.mean(bytes_mat, axis=1).astype(np.float32)
    num_zeros = np.sum(bytes_mat == 0, axis=1).astype(np.float32)

    # L1 payload gradient from previous frame
    grad = np.zeros(len(df), dtype=np.float32)
    if len(df) > 1:
        grad[1:] = np.sum(np.abs(bytes_mat[1:] - bytes_mat[:-1]), axis=1)

    feats = np.column_stack([ids_norm, bytes_mat, ent, var, mean, num_zeros, grad])
    return feats.astype(np.float32)


def make_sliding_windows(X_flat: np.ndarray, y: np.ndarray, L: int = WINDOW_LEN):
    """Build causal sliding windows of length L ending at each sample t."""
    N, F_dim = X_flat.shape
    X_win = np.zeros((N, L, F_dim), dtype=np.float32)
    for t in range(N):
        start = t - L + 1
        if start < 0:
            pad_len = -start
            X_win[t, pad_len:, :] = X_flat[0 : t + 1]
            # Left-replicate first frame for boundary stability
            X_win[t, :pad_len, :] = X_flat[0]
        else:
            X_win[t] = X_flat[start : t + 1]
    return X_win, y.copy()


def scale_windows(X_train_win, *other_wins):
    """Fit RobustScaler on training frames only, transform all window sets."""
    N_tr, L, F_dim = X_train_win.shape
    scaler = RobustScaler()
    scaler.fit(X_train_win.reshape(-1, F_dim))

    def _xf(arr):
        n, l, f = arr.shape
        return scaler.transform(arr.reshape(-1, f)).reshape(n, l, f).astype(np.float32)

    scaled_others = [_xf(a) for a in other_wins]
    return (_xf(X_train_win), *scaled_others, scaler)


def scale_target_domain(X_tgt_win):
    """Unsupervised per-domain RobustScaler for target vehicle (no labels used)."""
    n, l, f = X_tgt_win.shape
    tgt_scaler = RobustScaler()
    return tgt_scaler.fit_transform(X_tgt_win.reshape(-1, f)).reshape(n, l, f).astype(np.float32)


# ---------------------------------------------------------------------------
# 3. Neural Models: 1D-CNN, LSTM, Standard Self-Attention, and GRL-BSAN
# ---------------------------------------------------------------------------
class GradReverse(Function):
    @staticmethod
    def forward(ctx, x, lambd):
        ctx.lambd = lambd
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output.neg() * ctx.lambd, None


def grad_reverse(x, lambd=1.0):
    return GradReverse.apply(x, lambd)


class CNN1DIDS(nn.Module):
    def __init__(self, in_features: int, num_classes: int):
        super().__init__()
        self.conv1 = nn.Conv1d(in_features, 64, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(64, 64, kernel_size=3, padding=1)
        self.fc = nn.Linear(64, num_classes)

    def forward(self, x):
        # x: (B, L, F) -> (B, F, L)
        h = F.relu(self.conv1(x.transpose(1, 2)))
        h = F.relu(self.conv2(h))
        h = h.mean(dim=-1)
        return self.fc(h)


class LSTMIDS(nn.Module):
    def __init__(self, in_features: int, num_classes: int, hidden_dim: int = 128):
        super().__init__()
        self.lstm = nn.LSTM(in_features, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, num_classes)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])


class GRLBSAN(nn.Module):
    """
    Gradient-Reversal-Layer Balanced Self-Attention Network (GRL-BSAN).
    Can also act as Standard Self-Attention when domain head is unused.
    """
    def __init__(self, in_features: int, num_classes: int, d_model: int = 64, nhead: int = 4, dropout: float = 0.2):
        super().__init__()
        self.input_proj = nn.Linear(in_features, d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, WINDOW_LEN, d_model) * 0.02)
        self.mha = nn.MultiheadAttention(embed_dim=d_model, num_heads=nhead, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
        )
        self.norm2 = nn.LayerNorm(d_model)

        self.class_head = nn.Sequential(
            nn.Linear(d_model, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, num_classes),
        )
        self.domain_head = nn.Sequential(
            nn.Linear(d_model, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1),
        )

    def encode(self, x, return_attn: bool = False):
        h = self.input_proj(x) + self.pos_emb[:, : x.size(1), :]
        attn_out, attn_weights = self.mha(h, h, h, need_weights=return_attn)
        h = self.norm1(h + attn_out)
        h = self.norm2(h + self.ffn(h))
        pooled = h.mean(dim=1)
        if return_attn:
            return pooled, attn_weights
        return pooled

    def forward(self, x, lambd: float = 0.0, return_attn: bool = False):
        if return_attn:
            feat, attn = self.encode(x, return_attn=True)
        else:
            feat = self.encode(x, return_attn=False)
            attn = None
        cls_logits = self.class_head(feat)
        dom_logits = self.domain_head(grad_reverse(feat, lambd))
        if return_attn:
            return cls_logits, dom_logits, attn
        return cls_logits, dom_logits


# ---------------------------------------------------------------------------
# 4. Training & Evaluation Helpers
# ---------------------------------------------------------------------------
def compute_class_weights(y: np.ndarray, num_classes: int) -> torch.Tensor:
    counts = np.bincount(y, minlength=num_classes).astype(np.float32)
    counts = np.maximum(counts, 1.0)
    weights = len(y) / (num_classes * counts)
    # Smooth slightly with sqrt to avoid extreme gradient spikes on ultra-rare classes
    weights = np.sqrt(weights)
    weights = weights / weights.mean()
    return torch.tensor(weights, dtype=torch.float32, device=DEVICE)


def train_simple_nn(model, X_tr, y_tr, X_te, epochs=EPOCHS, lr=1e-3, weighted=False, num_classes=6):
    model = model.to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    crit = nn.CrossEntropyLoss(weight=compute_class_weights(y_tr, num_classes) if weighted else None)
    ds = TensorDataset(torch.tensor(X_tr), torch.tensor(y_tr, dtype=torch.long))
    loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=True)

    model.train()
    for _ in range(epochs):
        for xb, yb in loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            opt.zero_grad()
            out = model(xb)
            if isinstance(out, tuple):
                out = out[0]
            loss = crit(out, yb)
            loss.backward()
            opt.step()

    model.eval()
    t0 = time.perf_counter()
    with torch.no_grad():
        logits = model(torch.tensor(X_te, device=DEVICE))
        if isinstance(logits, tuple):
            logits = logits[0]
        probs = F.softmax(logits, dim=-1).cpu().numpy()
    elapsed_ms = ((time.perf_counter() - t0) * 1000.0) / max(len(X_te), 1)
    preds = probs.argmax(axis=1)
    return preds, probs, elapsed_ms


def train_grl_bsan(
    X_src_tr,
    y_src_tr,
    X_tgt_unlabeled,
    X_src_te,
    num_classes=6,
    epochs=EPOCHS,
    lr=1e-3,
    max_lambda=0.25,
    dom_weight=0.15,
    log_history=False,
):
    model = GRLBSAN(X_src_tr.shape[-1], num_classes=num_classes).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    cls_crit = nn.CrossEntropyLoss(weight=compute_class_weights(y_src_tr, num_classes))
    dom_crit = nn.BCEWithLogitsLoss()

    src_ds = TensorDataset(torch.tensor(X_src_tr), torch.tensor(y_src_tr, dtype=torch.long))
    src_loader = DataLoader(src_ds, batch_size=BATCH_SIZE, shuffle=True)

    # Sample target batch size matching source
    tgt_tensor = torch.tensor(X_tgt_unlabeled)
    history = []

    for ep in range(epochs):
        model.train()
        p = ep / max(epochs - 1, 1)
        lambd = max_lambda * (2.0 / (1.0 + math.exp(-10.0 * p)) - 1.0)
        ep_cls_loss = 0.0
        ep_dom_loss = 0.0
        steps = 0

        for xb, yb in src_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            idx_t = torch.randint(0, len(tgt_tensor), (len(xb),))
            xt = tgt_tensor[idx_t].to(DEVICE)

            opt.zero_grad()
            cls_logits, dom_src = model(xb, lambd=lambd)
            _, dom_tgt = model(xt, lambd=lambd)

            loss_c = cls_crit(cls_logits, yb)
            dom_labels = torch.cat(
                [torch.zeros(len(xb), 1, device=DEVICE), torch.ones(len(xt), 1, device=DEVICE)], dim=0
            )
            dom_preds = torch.cat([dom_src, dom_tgt], dim=0)
            loss_d = dom_crit(dom_preds, dom_labels)

            loss = loss_c + dom_weight * loss_d
            loss.backward()
            opt.step()

            ep_cls_loss += loss_c.item()
            ep_dom_loss += loss_d.item()
            steps += 1

        if log_history:
            model.eval()
            with torch.no_grad():
                logits_te, _ = model(torch.tensor(X_src_te, device=DEVICE), lambd=0.0)
                preds_te = logits_te.argmax(dim=-1).cpu().numpy()
            history.append(
                {
                    "epoch": ep + 1,
                    "lambda": round(lambd, 4),
                    "cls_loss": round(ep_cls_loss / max(steps, 1), 4),
                    "dom_loss": round(ep_dom_loss / max(steps, 1), 4),
                    "val_macro_f1": round(f1_score(y_src_te_global, preds_te, average="macro"), 4)
                    if "y_src_te_global" in globals()
                    else 0.0,
                }
            )

    model.eval()
    t0 = time.perf_counter()
    with torch.no_grad():
        logits, _ = model(torch.tensor(X_src_te, device=DEVICE), lambd=0.0)
        probs = F.softmax(logits, dim=-1).cpu().numpy()
    elapsed_ms = ((time.perf_counter() - t0) * 1000.0) / max(len(X_src_te), 1)
    preds = probs.argmax(axis=1)
    return model, preds, probs, elapsed_ms, history


def compute_metrics(y_true, y_pred, y_prob, num_classes=6):
    f1_mac = f1_score(y_true, y_pred, average="macro", zero_division=0)
    prec_mac = precision_score(y_true, y_pred, average="macro", zero_division=0)
    rec_mac = recall_score(y_true, y_pred, average="macro", zero_division=0)
    acc = float((y_true == y_pred).mean())

    # Binary Attack vs Benign Youden's J
    y_bin = (y_true > 0).astype(int)
    p_bin = (y_pred > 0).astype(int)
    tp = int(((y_bin == 1) & (p_bin == 1)).sum())
    tn = int(((y_bin == 0) & (p_bin == 0)).sum())
    fp = int(((y_bin == 0) & (p_bin == 1)).sum())
    fn = int(((y_bin == 1) & (p_bin == 0)).sum())
    sens = tp / max(tp + fn, 1)
    spec = tn / max(tn + fp, 1)
    youden_j = sens + spec - 1.0

    y_onehot = label_binarize(y_true, classes=list(range(num_classes)))
    auprc = average_precision_score(y_onehot, y_prob, average="macro")
    return {
        "Accuracy": acc,
        "Precision_Macro": prec_mac,
        "Recall_Macro": rec_mac,
        "F1_Macro": f1_mac,
        "Youden_J": youden_j,
        "AUPRC_Macro": auprc,
    }


# ---------------------------------------------------------------------------
# 5. Main Experimental Pipeline
# ---------------------------------------------------------------------------
def main():
    print(f"Running unified GRL-BSAN pipeline on {DEVICE}...")
    df_raw, df_dedup = load_ciciov2024()
    df_car = load_car_hacking()

    # Compute per-frame features and sliding windows
    X_dedup_flat = compute_frame_features(df_dedup)
    y_dedup = df_dedup["label_idx"].to_numpy(dtype=np.int64)
    X_dedup_win, y_dedup_win = make_sliding_windows(X_dedup_flat, y_dedup, L=WINDOW_LEN)

    X_car_flat = compute_frame_features(df_car)
    y_car = df_car["label_idx"].to_numpy(dtype=np.int64)
    X_car_win, y_car_win = make_sliding_windows(X_car_flat, y_car, L=WINDOW_LEN)

    # -----------------------------------------------------------------------
    # Experiment A: Raw (Leaky) vs CAD Deduplicated ("Accuracy Trap")
    # -----------------------------------------------------------------------
    print("\n=== Experiment A: Raw vs CAD Deduplicated (Accuracy Trap) ===")
    # Subsample raw proportionally or run on 100k stratified sample for fast exact RF/Attention check
    sss_raw = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
    raw_idx_sub, _ = next(StratifiedShuffleSplit(n_splits=1, train_size=100000, random_state=SEED).split(df_raw, df_raw["label_idx"]))
    df_raw_sub = df_raw.iloc[raw_idx_sub].reset_index(drop=True)
    X_raw_flat = compute_frame_features(df_raw_sub)
    y_raw_sub = df_raw_sub["label_idx"].to_numpy(dtype=np.int64)
    X_raw_win, _ = make_sliding_windows(X_raw_flat, y_raw_sub, L=WINDOW_LEN)
    tr_r, te_r = next(sss_raw.split(X_raw_win, y_raw_sub))
    X_r_tr, X_r_te, _ = scale_windows(X_raw_win[tr_r], X_raw_win[te_r])
    preds_raw, probs_raw, _ = train_simple_nn(
        GRLBSAN(X_r_tr.shape[-1], num_classes=6), X_r_tr, y_raw_sub[tr_r], X_r_te, epochs=15, weighted=True
    )
    raw_metrics = compute_metrics(y_raw_sub[te_r], preds_raw, probs_raw)
    print(f"Raw (Leaky) Self-Attention -> Macro-F1: {raw_metrics['F1_Macro']:.4f}, Acc: {raw_metrics['Accuracy']:.4f}")

    # -----------------------------------------------------------------------
    # Experiment B: 5-Fold Stratified Cross-Validation on CAD Deduplicated Data
    # -----------------------------------------------------------------------
    print("\n=== Experiment B: 5-Fold Stratified CV on CAD Deduplicated CICIoV2024 ===")
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    model_names = ["RandomForest", "XGBoost", "1D-CNN", "LSTM", "Self-Attention", "GRL-BSAN"]
    cv_records = {m: [] for m in model_names}
    cv_latencies = {m: [] for m in model_names}
    all_y_true_grl, all_y_pred_grl = [], []
    best_grl_model = None
    best_scaler = None
    best_fold_data = None

    for fold, (tr_idx, te_idx) in enumerate(skf.split(X_dedup_win, y_dedup_win), 1):
        X_tr, X_te, scaler = scale_windows(X_dedup_win[tr_idx], X_dedup_win[te_idx])
        X_car_scaled = scale_target_domain(X_car_win)
        y_tr, y_te = y_dedup_win[tr_idx], y_dedup_win[te_idx]

        # Tabular flattened representation for RF and XGBoost (mean + last frame)
        X_tr_tab = np.hstack([X_tr[:, -1, :], X_tr.mean(axis=1)])
        X_te_tab = np.hstack([X_te[:, -1, :], X_te.mean(axis=1)])

        # 1. Random Forest
        rf = RandomForestClassifier(n_estimators=150, class_weight="balanced", random_state=SEED, n_jobs=-1)
        rf.fit(X_tr_tab, y_tr)
        t0 = time.perf_counter()
        p_rf = rf.predict(X_te_tab)
        lat_rf = ((time.perf_counter() - t0) * 1000.0) / len(X_te_tab)
        cv_records["RandomForest"].append(compute_metrics(y_te, p_rf, rf.predict_proba(X_te_tab)))
        cv_latencies["RandomForest"].append(lat_rf)

        # 2. XGBoost
        xgb_clf = xgb.XGBClassifier(n_estimators=150, max_depth=6, learning_rate=0.1, random_state=SEED, eval_metric="mlogloss")
        xgb_clf.fit(X_tr_tab, y_tr)
        t0 = time.perf_counter()
        p_xgb = xgb_clf.predict(X_te_tab)
        lat_xgb = ((time.perf_counter() - t0) * 1000.0) / len(X_te_tab)
        cv_records["XGBoost"].append(compute_metrics(y_te, p_xgb, xgb_clf.predict_proba(X_te_tab)))
        cv_latencies["XGBoost"].append(lat_xgb)

        # 3. 1D-CNN
        p_cnn, prob_cnn, lat_cnn = train_simple_nn(CNN1DIDS(X_tr.shape[-1], 6), X_tr, y_tr, X_te, weighted=True)
        cv_records["1D-CNN"].append(compute_metrics(y_te, p_cnn, prob_cnn))
        cv_latencies["1D-CNN"].append(lat_cnn)

        # 4. LSTM
        p_lstm, prob_lstm, lat_lstm = train_simple_nn(LSTMIDS(X_tr.shape[-1], 6), X_tr, y_tr, X_te, weighted=True)
        cv_records["LSTM"].append(compute_metrics(y_te, p_lstm, prob_lstm))
        cv_latencies["LSTM"].append(lat_lstm)

        # 5. Standard Self-Attention (no GRL, unweighted)
        p_sa, prob_sa, lat_sa = train_simple_nn(GRLBSAN(X_tr.shape[-1], 6), X_tr, y_tr, X_te, weighted=False)
        cv_records["Self-Attention"].append(compute_metrics(y_te, p_sa, prob_sa))
        cv_latencies["Self-Attention"].append(lat_sa)

        # 6. GRL-BSAN (Cost-Sensitive + GRL)
        global y_src_te_global
        y_src_te_global = y_te
        grl_model, p_grl, prob_grl, lat_grl, hist = train_grl_bsan(
            X_tr, y_tr, X_car_scaled, X_te, log_history=(fold == 1)
        )
        m_grl = compute_metrics(y_te, p_grl, prob_grl)
        cv_records["GRL-BSAN"].append(m_grl)
        cv_latencies["GRL-BSAN"].append(lat_grl)
        all_y_true_grl.append(y_te)
        all_y_pred_grl.append(p_grl)

        if fold == 1:
            best_grl_model = grl_model
            best_scaler = scaler
            best_fold_data = (X_tr, y_tr, X_te, y_te, X_car_scaled, y_car_win, hist)

        print(f"Fold {fold}/5 | RF F1={cv_records['RandomForest'][-1]['F1_Macro']:.4f} | "
              f"XGB F1={cv_records['XGBoost'][-1]['F1_Macro']:.4f} | "
              f"SA F1={cv_records['Self-Attention'][-1]['F1_Macro']:.4f} | "
              f"GRL-BSAN F1={m_grl['F1_Macro']:.4f}")

    # Summarize 5-fold CV
    summary_rows = []
    for m in model_names:
        df_m = pd.DataFrame(cv_records[m])
        summary_rows.append(
            {
                "Model": m,
                "F1_Macro_Mean": round(df_m["F1_Macro"].mean(), 4),
                "F1_Macro_Std": round(df_m["F1_Macro"].std(), 4),
                "Precision_Mean": round(df_m["Precision_Macro"].mean(), 4),
                "Recall_Mean": round(df_m["Recall_Macro"].mean(), 4),
                "Accuracy_Mean": round(df_m["Accuracy"].mean(), 4),
                "Youden_J_Mean": round(df_m["Youden_J"].mean(), 4),
                "AUPRC_Mean": round(df_m["AUPRC_Macro"].mean(), 4),
                "Inference_ms_per_sample": round(float(np.mean(cv_latencies[m])), 4),
            }
        )
    cv_summary_df = pd.DataFrame(summary_rows)
    cv_summary_df.to_csv(OUT_DIR / "cv_model_comparison.csv", index=False)
    print("\n=== 5-Fold CV Summary ===")
    print(cv_summary_df.to_string(index=False))

    # Accuracy Trap Table
    sa_clean = cv_summary_df[cv_summary_df["Model"] == "Self-Attention"].iloc[0]
    trap_df = pd.DataFrame(
        [
            {"Condition": "Raw Dataset (Leaky)", "Precision": round(raw_metrics["Precision_Macro"], 4), "Recall": round(raw_metrics["Recall_Macro"], 4), "F1_Macro": round(raw_metrics["F1_Macro"], 4)},
            {"Condition": "CAD Deduplicated", "Precision": sa_clean["Precision_Mean"], "Recall": sa_clean["Recall_Mean"], "F1_Macro": sa_clean["F1_Macro_Mean"]},
        ]
    )
    trap_df.to_csv(OUT_DIR / "accuracy_trap_results.csv", index=False)

    # Pooled class-wise report for GRL-BSAN across all 5 folds
    y_true_all = np.concatenate(all_y_true_grl)
    y_pred_all = np.concatenate(all_y_pred_grl)
    rep = classification_report(y_true_all, y_pred_all, target_names=CIC_CLASSES, output_dict=True, zero_division=0)
    class_rows = []
    for cname in CIC_CLASSES:
        class_rows.append(
            {
                "Class": cname,
                "Precision": round(rep[cname]["precision"], 4),
                "Recall": round(rep[cname]["recall"], 4),
                "F1_Score": round(rep[cname]["f1-score"], 4),
                "Support": int(rep[cname]["support"]),
            }
        )
    class_rows.append(
        {
            "Class": "Macro Average",
            "Precision": round(rep["macro avg"]["precision"], 4),
            "Recall": round(rep["macro avg"]["recall"], 4),
            "F1_Score": round(rep["macro avg"]["f1-score"], 4),
            "Support": int(rep["macro avg"]["support"]),
        }
    )
    pd.DataFrame(class_rows).to_csv(OUT_DIR / "classwise_5fold.csv", index=False)

    # -----------------------------------------------------------------------
    # Experiment C: Feature Ablation Study (5-Fold CV)
    # -----------------------------------------------------------------------
    print("\n=== Experiment C: 5-Fold Feature Ablation ===")
    ablation_configs = [
        ("Raw Bytes Only (D0-D7)", list(range(1, 9)), False),
        ("Bytes + CAN ID", list(range(0, 9)), False),
        ("Full Features (No GRL)", list(range(0, 14)), False),
        ("Full Features + GRL-BSAN", list(range(0, 14)), True),
    ]
    ablation_rows = []
    for cfg_name, col_idx, use_grl in ablation_configs:
        f1s, accs, spoof_f1s = [], [], []
        for fold, (tr_idx, te_idx) in enumerate(skf.split(X_dedup_win, y_dedup_win), 1):
            X_tr, X_te, _ = scale_windows(X_dedup_win[tr_idx], X_dedup_win[te_idx])
            X_car_scaled = scale_target_domain(X_car_win)
            y_tr, y_te = y_dedup_win[tr_idx], y_dedup_win[te_idx]
            X_tr_sub = X_tr[:, :, col_idx]
            X_te_sub = X_te[:, :, col_idx]
            if use_grl:
                _, p, _, _, _ = train_grl_bsan(X_tr_sub, y_tr, X_car_scaled[:, :, col_idx], X_te_sub)
            else:
                p, _, _ = train_simple_nn(GRLBSAN(len(col_idx), 6), X_tr_sub, y_tr, X_te_sub, weighted=True)
            f1s.append(f1_score(y_te, p, average="macro", zero_division=0))
            accs.append(float((y_te == p).mean()))
            per_cls = f1_score(y_te, p, average=None, labels=[2, 3, 4, 5], zero_division=0)
            spoof_f1s.append(float(np.mean(per_cls)))
        ablation_rows.append(
            {
                "Configuration": cfg_name,
                "Accuracy_Mean": round(float(np.mean(accs)), 4),
                "F1_Macro_Mean": round(float(np.mean(f1s)), 4),
                "F1_Macro_Std": round(float(np.std(f1s)), 4),
                "Spoofing_F1_Mean": round(float(np.mean(spoof_f1s)), 4),
            }
        )
    ablation_df = pd.DataFrame(ablation_rows)
    ablation_df.to_csv(OUT_DIR / "ablation_5fold.csv", index=False)
    print(ablation_df.to_string(index=False))

    # -----------------------------------------------------------------------
    # Experiment D: Cross-Vehicle Generalization (Ford -> Kia)
    # -----------------------------------------------------------------------
    print("\n=== Experiment D: Cross-Vehicle Generalization (Ford -> Kia) ===")
    X_tr_f, X_te_f, X_car_f, y_tr_f, y_te_f, y_car_f = (
        best_fold_data[0],
        best_fold_data[2],
        best_fold_data[4],
        best_fold_data[1],
        best_fold_data[3],
        best_fold_data[5],
    )
    # 1. Standard Attention (ID-Locked)
    sa_id = GRLBSAN(14, 6)
    p_sa_f, _, _ = train_simple_nn(sa_id, X_tr_f, y_tr_f, X_te_f, weighted=True)
    sa_id.eval()
    with torch.no_grad():
        p_sa_k = sa_id(torch.tensor(X_car_f, device=DEVICE))[0].argmax(dim=-1).cpu().numpy()

    # 2. Behavioral-Only (No CAN ID)
    sa_beh = GRLBSAN(13, 6)
    p_beh_f, _, _ = train_simple_nn(sa_beh, X_tr_f[:, :, 1:], y_tr_f, X_te_f[:, :, 1:], weighted=True)
    sa_beh.eval()
    with torch.no_grad():
        p_beh_k = sa_beh(torch.tensor(X_car_f[:, :, 1:], device=DEVICE))[0].argmax(dim=-1).cpu().numpy()

    # 3. GRL-BSAN (Trained on Ford + Unlabeled Kia target)
    best_grl_model.eval()
    with torch.no_grad():
        p_grl_f = best_grl_model(torch.tensor(X_te_f, device=DEVICE))[0].argmax(dim=-1).cpu().numpy()
        p_grl_k = best_grl_model(torch.tensor(X_car_f, device=DEVICE))[0].argmax(dim=-1).cpu().numpy()

    def _bin_f1(y_t, p_t):
        return f1_score((y_t > 0).astype(int), (p_t > 0).astype(int), average="macro", zero_division=0)

    # Also evaluate on shared attack subset (Benign, DoS, RPM) in Car-Hacking
    shared_mask = df_car["attack_type"].isin(["BENIGN", "DoS", "RPM"]).to_numpy()

    cross_rows = []
    for name, pf, pk in [
        ("Standard Attention (ID-Locked)", p_sa_f, p_sa_k),
        ("Behavioral-Only (No IDs)", p_beh_f, p_beh_k),
        ("GRL-BSAN (Proposed)", p_grl_f, p_grl_k),
    ]:
        f1_w = _bin_f1(y_te_f, pf)
        f1_c = _bin_f1(y_car_f, pk)
        f1_shared = _bin_f1(y_car_f[shared_mask], pk[shared_mask])
        ret = 100.0 * (f1_c / max(f1_w, 1e-6))
        cross_rows.append(
            {
                "Strategy": name,
                "Within_Domain_Ford_BinF1": round(f1_w, 4),
                "Cross_Domain_Kia_All_BinF1": round(f1_c, 4),
                "Cross_Domain_Kia_Shared_BinF1": round(f1_shared, 4),
                "Retention_Pct": round(ret, 1),
            }
        )
    cross_df = pd.DataFrame(cross_rows)
    cross_df.to_csv(OUT_DIR / "cross_vehicle_results.csv", index=False)
    print(cross_df.to_string(index=False))

    # -----------------------------------------------------------------------
    # Experiment E: Real SHAP + LIME & XAI Consistency Score (X_cs)
    # -----------------------------------------------------------------------
    print("\n=== Experiment E: SHAP + LIME & XAI Consistency Score (X_cs) ===")
    # Use last-frame features wrapped around GRL-BSAN and Standard Attention for tabular SHAP/LIME
    def _predict_fn_factory(net):
        def _pred(x_2d):
            # Broadcast 2D frame to (N, L, F) window
            x_3d = np.repeat(x_2d[:, None, :], WINDOW_LEN, axis=1).astype(np.float32)
            net.eval()
            with torch.no_grad():
                logits = net(torch.tensor(x_3d, device=DEVICE))[0]
                probs = F.softmax(logits, dim=-1).cpu().numpy()
            # Return attack probability (1 - P(Benign))
            return np.column_stack([probs[:, 0], 1.0 - probs[:, 0]])
        return _pred

    bg = X_tr_f[:50, -1, :]
    src_sample = X_te_f[:60, -1, :]
    tgt_sample = X_car_f[:60, -1, :]

    def _compute_xcs(net, k=3):
        pred_fn = _predict_fn_factory(net)
        exp = shap.KernelExplainer(lambda x: pred_fn(x)[:, 1], bg)
        sv_src = np.abs(exp.shap_values(src_sample, nsamples=60)).mean(axis=0)
        sv_tgt = np.abs(exp.shap_values(tgt_sample, nsamples=60)).mean(axis=0)
        top_src = set(np.argsort(sv_src)[-k:].tolist())
        top_tgt = set(np.argsort(sv_tgt)[-k:].tolist())
        xcs = len(top_src & top_tgt) / float(k)
        return xcs, [FEATURE_NAMES[i] for i in top_src], [FEATURE_NAMES[i] for i in top_tgt]

    xcs_sa, sa_top_s, sa_top_t = _compute_xcs(sa_id, k=3)
    xcs_grl, grl_top_s, grl_top_t = _compute_xcs(best_grl_model, k=3)

    # Also compute LIME agreement on 10 attack samples
    lime_exp = LimeTabularExplainer(bg, feature_names=FEATURE_NAMES, class_names=["Benign", "Attack"], mode="classification", random_state=SEED)
    grl_pred_fn = _predict_fn_factory(best_grl_model)
    lime_agreements = []
    for i in range(min(10, len(src_sample))):
        e = lime_exp.explain_instance(src_sample[i], grl_pred_fn, num_features=3, num_samples=200)
        lime_feats = set(f[0].split(" ")[0] for f in e.as_list())
        overlap = len(lime_feats & set(grl_top_s)) / 3.0
        lime_agreements.append(overlap)

    xai_df = pd.DataFrame(
        [
            {"Model": "Standard Attention", "X_cs_K3": round(xcs_sa, 4), "Source_Top3": ", ".join(sa_top_s), "Target_Top3": ", ".join(sa_top_t)},
            {"Model": "GRL-BSAN", "X_cs_K3": round(xcs_grl, 4), "Source_Top3": ", ".join(grl_top_s), "Target_Top3": ", ".join(grl_top_t)},
        ]
    )
    xai_df.to_csv(OUT_DIR / "xai_consistency_results.csv", index=False)
    print(xai_df.to_string(index=False))
    print(f"LIME-SHAP Top-3 Mean Agreement (10 samples): {np.mean(lime_agreements):.4f}")

    # -----------------------------------------------------------------------
    # Save Real GRL Training History & Plot
    # -----------------------------------------------------------------------
    hist_df = pd.DataFrame(best_fold_data[6])
    hist_df.to_csv(OUT_DIR / "grl_training_history.csv", index=False)

    fig, ax1 = plt.subplots(figsize=(8, 5))
    ax1.plot(hist_df["epoch"], hist_df["cls_loss"], "b-o", markersize=4, label="Classification Loss")
    ax1.plot(hist_df["epoch"], hist_df["dom_loss"], "r--s", markersize=4, label="Domain Loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax2 = ax1.twinx()
    ax2.plot(hist_df["epoch"], hist_df["val_macro_f1"], "g-^", markersize=4, label="Val Macro-F1")
    ax2.plot(hist_df["epoch"], hist_df["lambda"], "k:", linewidth=2, label="GRL Lambda")
    ax2.set_ylabel("Macro-F1 / Lambda")
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="center right")
    plt.title("GRL-BSAN Real Training Dynamics (Fold 1)")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "grl_training_dynamics.png", dpi=300)
    plt.close()

    print("\nAll experiments completed successfully! Results saved to:", OUT_DIR)


if __name__ == "__main__":
    main()
