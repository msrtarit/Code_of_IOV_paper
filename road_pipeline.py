"""
Replication of the evaluation-protocol study on the ROAD CAN dataset (Verma et al., 2024).

ROAD was recorded on a single vehicle on a dynamometer and on the road. Unlike CICIoV2024 it has
real timestamps, and its targeted attacks reuse legitimate CAN identifiers. The "_masquerade"
captures remove the legitimate frames of the target identifier during the injection, so the
attacker's frames replace them instead of conflicting with them (Miller & Valasek). This script
uses the masquerade captures and the three fuzzing captures.

Labels come from the official metadata (attacks/capture_metadata.json): a frame is an attack
frame iff its timestamp lies in the injection interval, its identifier is the injected identifier
(any identifier for fuzzing), and its payload matches the injected byte pattern ('X' = wildcard).
In every masquerade capture this marks every frame of the target identifier inside the interval.

The accelerator captures carry no injected frames (no frame-level labels) and are not used.
The coolant-temperature attack has a single capture (43 injected frames, one signature); it is
reported in the audit but excluded from the classifiers because capture-held-out evaluation
needs at least two captures per class.

Experiments (written to results/road_*.csv; figure results/figures/fig_road_protocols.png)
  R0  Audit: raw frames, unique (ID + payload) signatures, attack identifiers and how often
      benign traffic uses them, attack signatures that also occur as benign frames.
  R1  Protocols with identical model settings, per-frame features (same 13 as CICIoV2024):
        P1 random frame split, P2 signature-grouped split, P3 deduplicated CV,
        P4 capture-held-out split (train on two captures of every attack, test on the third).
  R2  Same, adding three per-identifier context features computed from the capture's
      time order (log inter-arrival time, bytes changed and bits changed versus the previous
      frame of the same identifier), under P1 and P4.

Run:  python road_pipeline.py [--quick]
"""

import argparse
import json
import re
import sys
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

import iov_ids_pipeline as base

ROAD_DIR = base.DATA_ROOT / "ROAD" / "extracted" / "road" / "attacks"
OUT_DIR, FIG_DIR = base.OUT_DIR, base.FIG_DIR

# capture prefix -> class name (coolant kept for the audit only)
ATTACKS = {
    "fuzzing_attack": "Fuzzing",
    "correlated_signal_attack": "CorrelatedSignal",
    "max_speedometer_attack": "MaxSpeedometer",
    "reverse_light_on_attack": "ReverseLightOn",
    "reverse_light_off_attack": "ReverseLightOff",
    "max_engine_coolant_temp_attack": "MaxCoolantTemp",
}
CLASSES = ["BENIGN", "Fuzzing", "CorrelatedSignal", "MaxSpeedometer", "ReverseLightOn", "ReverseLightOff"]
CTX_NAMES = ["LogInterArrival", "BytesChanged", "BitsChanged"]
LINE = re.compile(r"\(([\d.]+)\)\s+\S+\s+([0-9A-Fa-f]+)#([0-9A-Fa-f]*)")

SUB = dict(benign=12000, attack_cap=1500, repeats=3)


def parse_log(path):
    t, ids, data = [], [], []
    with open(path) as fh:
        for line in fh:
            m = LINE.match(line)
            if m:
                t.append(float(m.group(1)))
                ids.append(int(m.group(2), 16))
                data.append(m.group(3).upper().ljust(16, "0")[:16])
    df = pd.DataFrame({"t": t, "id": ids, "hex": data})
    df["elapsed"] = df["t"] - df["t"].iloc[0]
    by = np.frombuffer(bytes.fromhex("".join(df["hex"])), dtype=np.uint8).reshape(-1, 8)
    for i in range(8):
        df[f"d{i}"] = by[:, i].astype(np.int64)
    return df


def context_features(df):
    """Per-identifier context in capture time order (uses only earlier frames, never labels)."""
    df = df.sort_values("t", kind="stable")
    B = df[base.BYTE_COLS].to_numpy(dtype=np.int64)
    prevB = df.groupby("id")[base.BYTE_COLS].shift(1)
    first = prevB.isna().any(axis=1).to_numpy()
    P = prevB.fillna(0).to_numpy(dtype=np.int64)
    dt = df.groupby("id")["t"].diff().to_numpy()
    ctx = pd.DataFrame(index=df.index)
    ctx["LogInterArrival"] = np.where(first, 0.0, np.log10(np.nan_to_num(dt, nan=1.0) + 1e-6))
    ctx["BytesChanged"] = np.where(first, -1, (B != P).sum(axis=1))
    ctx["BitsChanged"] = np.where(first, -1, np.unpackbits((B ^ P).astype(np.uint8), axis=1).sum(axis=1).astype(np.int64))
    return ctx.sort_index()


def load_road():
    meta = json.loads((ROAD_DIR / "capture_metadata.json").read_text())
    frames = []
    for name, m in meta.items():
        prefix = re.sub(r"(_\d+)?(_masquerade)?$", "", name)
        if prefix not in ATTACKS or m["injection_interval"] is None:
            continue
        is_fuzz = prefix == "fuzzing_attack"
        if not is_fuzz and not name.endswith("_masquerade"):
            continue  # use masquerade version of targeted attacks
        cap = int(re.search(r"_(\d+)(_masquerade)?$", name).group(1)) if re.search(r"_(\d+)(_masquerade)?$", name) else 1
        df = parse_log(ROAD_DIR / f"{name}.log")
        a, b = m["injection_interval"]
        rx = "^" + m["injection_data_str"].replace("X", ".") + "$"
        lab = df["elapsed"].between(a, b) & df["hex"].str.match(rx)
        if not is_fuzz:
            lab &= df["id"] == int(m["injection_id"], 16)
        df = pd.concat([df, context_features(df)], axis=1)
        df["attack_type"] = np.where(lab, ATTACKS[prefix], "BENIGN")
        df["capture"] = name
        df["capture_idx"] = cap
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def audit(df):
    rows, id_rows = [], []
    sig = base.signature_ids(df)
    ben = df["attack_type"].to_numpy() == "BENIGN"
    ben_sigs = set(sig[ben])
    ben_ids = df.loc[ben, "id"]
    for cls in ["BENIGN"] + list(ATTACKS.values()):
        m = df["attack_type"].to_numpy() == cls
        rows.append(dict(Dataset="ROAD", Class=cls, Raw_Frames=int(m.sum()), Captures=int(df.loc[m, "capture"].nunique()),
                         Unique_Signatures=int(len(set(sig[m]))), Unique_CAN_IDs=int(df.loc[m, "id"].nunique())))
        if cls != "BENIGN":
            ids = sorted(df.loc[m, "id"].unique())
            id_rows.append(dict(Class=cls, Attack_CAN_IDs=" ".join(hex(i) for i in ids) if len(ids) <= 5 else f"{len(ids)} IDs",
                                Attack_IDs_Seen_In_Benign=int(np.isin(ids, ben_ids.unique()).sum()),
                                Benign_Frames_With_Same_IDs=int(ben_ids.isin(ids).sum()),
                                Attack_Signatures_Also_Benign=int(len(set(sig[m]) & ben_sigs))))
    out = pd.DataFrame(rows)
    out["Reduction_Pct"] = 100 * (1 - out["Unique_Signatures"] / out["Raw_Frames"])
    out = pd.concat([out, pd.DataFrame([dict(Dataset="ROAD", Class="Total", Raw_Frames=len(df),
                                             Captures=df["capture"].nunique(), Unique_Signatures=len(set(sig)),
                                             Unique_CAN_IDs=df["id"].nunique(),
                                             Reduction_Pct=100 * (1 - len(set(sig)) / len(df)))])])
    return out, pd.DataFrame(id_rows)


def capture_cv(X, y, groups, models, seeds, tag, feat_idx=None):
    """Leave-one-capture-index-out: fold k tests every capture numbered k (1, 2, 3)."""
    pooled = []
    folds = sorted(np.unique(groups))
    for r, s in enumerate(seeds):
        for mname in models:
            oof, score = np.zeros(len(y), dtype=int), np.zeros(len(y))
            for k in folds:
                tr, te = np.where(groups != k)[0], np.where(groups == k)[0]
                p = base.build_and_predict(mname, X[tr], y[tr], X[te], s * 100 + int(k), feat_idx=feat_idx)
                oof[te], score[te] = p.argmax(1), 1.0 - p[:, 0]
            pm = base.pooled_metrics(y, oof)
            pm["Attack_AUROC"] = roc_auc_score((y > 0).astype(int), score)
            pooled.append(dict(Model=mname, Repeat=r, **pm))
            print(f"  [{tag}] repeat {r} {mname:15s} MacroF1={pm['Macro_F1']:.4f} AttackF1={pm['Attack_F1']:.4f} "
                  f"AttackRecall={pm['Attack_Recall']:.4f} FPR={pm['Benign_FPR']:.5f}", flush=True)
    return pd.DataFrame(pooled)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(6)
    # point the shared model / metric code at the ROAD label set
    base.CIC_CLASSES, base.N_CLS = CLASSES, len(CLASSES)
    if args.quick:
        base.CFG.update(epochs=3)
        SUB.update(benign=3000, attack_cap=300, repeats=1)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sys.stdout = base.Tee(OUT_DIR / "run_log_road.txt")
    t0 = time.time()
    print("Config:", json.dumps(base.CFG), json.dumps(SUB))

    print("\n=== R0 ROAD audit ===")
    df = load_road()
    aud, ids = audit(df)
    aud.to_csv(OUT_DIR / "road_r0_audit.csv", index=False)
    ids.to_csv(OUT_DIR / "road_r0_attack_ids.csv", index=False)
    print(aud.to_string(index=False))
    print(ids.to_string(index=False))

    df = df[df["attack_type"].isin(CLASSES)].reset_index(drop=True)
    df["label_idx"] = df["attack_type"].map({c: i for i, c in enumerate(CLASSES)}).astype(np.int64)

    # class-capped stratified subsample (natural prevalence is ~2% attack frames)
    rng = np.random.default_rng(0)
    parts = []
    for c in range(len(CLASSES)):
        idx = np.where(df["label_idx"].to_numpy() == c)[0]
        n = SUB["benign"] if c == 0 else min(SUB["attack_cap"], len(idx))
        parts.append(rng.choice(idx, size=n, replace=False))
    sub = df.iloc[np.concatenate(parts)].reset_index(drop=True)
    print("Subsample class counts:", sub["attack_type"].value_counts().to_dict())
    X = base.frame_features(sub)
    Xc = np.column_stack([X, sub[CTX_NAMES].to_numpy(dtype=np.float32)])
    y = sub["label_idx"].to_numpy()
    g_sig = pd.factorize(base.signature_ids(sub))[0]
    g_cap = sub["capture_idx"].to_numpy()

    dd = base.cad_deduplicate(sub.sort_values(["capture", "t"]).reset_index(drop=True))
    X_dd, y_dd = base.frame_features(dd), dd["label_idx"].to_numpy()
    print(f"Deduplicated subsample: {len(dd)} frames; class counts {np.bincount(y_dd, minlength=len(CLASSES)).tolist()}")

    models = ["Signature-Lookup", "ID-Lookup", "RandomForest", "XGBoost", "BSAN"]
    R = SUB["repeats"]
    print("\n=== R1 ROAD protocols, per-frame features ===")
    res = {
        "P1 Random frame split": base.run_cv(X, y, models, R, 300, tag="ROAD P1")[0],
        "P2 Signature-grouped split": base.run_cv(X, y, models, R, 300, groups=g_sig, tag="ROAD P2")[0],
        "P3 Deduplicated CV (CAD)": base.run_cv(X_dd, y_dd, models, R, 300, tag="ROAD P3")[0],
        "P4 Capture-held-out split": capture_cv(X, y, g_cap, models, [300 + r for r in range(R)], "ROAD P4"),
    }
    print("\n=== R2 ROAD protocols, per-frame + per-identifier context features ===")
    ctx_models = ["RandomForest", "XGBoost", "BSAN"]
    res_ctx = {
        "P1 Random frame split": base.run_cv(Xc, y, ctx_models, R, 300, tag="ROAD P1 +ctx")[0],
        "P4 Capture-held-out split": capture_cv(Xc, y, g_cap, ctx_models, [300 + r for r in range(R)], "ROAD P4 +ctx"),
    }

    cols = ["Macro_F1", "Attack_F1", "Attack_Recall", "Benign_FPR", "Attack_AUROC"]
    summ, per_rep = [], []
    for feats, store in [("Frame (13)", res), ("Frame + context (16)", res_ctx)]:
        for proto, pooled in store.items():
            s = base.summarize(pooled, cols)
            s.insert(0, "Protocol", proto)
            s.insert(1, "Features", feats)
            summ.append(s)
            per_rep.append(pooled.assign(Protocol=proto, Features=feats))
    summ = pd.concat(summ)
    summ.to_csv(OUT_DIR / "road_r1_protocols.csv", index=False)
    pd.concat(per_rep).to_csv(OUT_DIR / "road_r1_per_repeat.csv", index=False)
    print(summ.to_string(index=False))
    make_figure(summ)
    print(f"\nTotal ROAD runtime: {(time.time() - t0) / 60:.1f} min")


def make_figure(summ):
    import matplotlib.pyplot as plt
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    s = summ[summ["Features"] == "Frame (13)"]
    protos = list(dict.fromkeys(s["Protocol"]))
    models = list(dict.fromkeys(s["Model"]))
    colors = ["#9e9e9e", "#616161", "#1f77b4", "#2ca02c", "#ff7f0e"]
    fig, ax = plt.subplots(figsize=(8.5, 3.6))
    w = 0.8 / len(models)
    for j, m in enumerate(models):
        v = [s[(s["Protocol"] == p) & (s["Model"] == m)]["Attack_F1_Mean"].iloc[0] for p in protos]
        e = [s[(s["Protocol"] == p) & (s["Model"] == m)]["Attack_F1_Std"].iloc[0] for p in protos]
        ax.bar(np.arange(len(protos)) + (j - (len(models) - 1) / 2) * w, v, w, yerr=e, label=m,
               color=colors[j % len(colors)], capsize=2)
    ax.set_xticks(np.arange(len(protos)))
    ax.set_xticklabels([p.replace(" split", "").replace(" (CAD)", "") for p in protos], fontsize=8)
    ax.set_ylabel("Attack F1 (pooled out-of-fold)")
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=7, ncol=5, loc="upper center", bbox_to_anchor=(0.5, 1.18), frameon=False)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_road_protocols.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
