"""
Control analyses for the ROAD capture-held-out results (P4). Same captures, labels, capped subsample
(seed 0), folds and model settings as road_pipeline.py / road_supplement.py.

  C1  Injected-byte control. The 0xd0 attacks write one byte (byte 2 = 0x0C / 0x04 for reverse light on /
      off, byte 5 = 0xFF for the speedometer); the other bytes keep the live vehicle state. Both reverse-light
      values also occur in benign 0xd0 traffic. Every model is retrained and tested on three views of the
      0xd0 frames (all other identifiers unchanged; derived features recomputed):
        original       all eight bytes
        masked         bytes 2 and 5 of every 0xd0 frame set to 0 (the injected values are hidden)
        injected_only  all bytes of every 0xd0 frame except 2 and 5 set to 0 (only the injected values remain)
      If recall survives masking, the detector uses the context bytes, not the manipulation.
  C2  Operating points (original view). Attack score = 1 - P(benign). For each threshold: recall and FPR on the
      capped test set (seen / novel signatures) and on every frame of the held-out captures (natural
      prevalence), false alarms, alarm bursts (false alarms of one capture separated by > 1 s start a new
      burst), false alarms on 0xd0, inside an injection interval, and in the coolant capture.
      Also the Random Forest trained on every frame of the training captures (one seed).
  C3  Per-capture spread: recall and FPR of each fold (capture index) for the original view.

Writes results/supp_road_controls_*.csv and results/figures/fig_road_operating.png.
Run:  python road_controls.py [--quick]
"""
import argparse
import json
import sys
import time

import numpy as np
import pandas as pd
import torch

import iov_ids_pipeline as base
import road_pipeline as rp
import road_supplement as rs  # also installs the batched neural predictor

CLASSES = rp.CLASSES
NC = len(CLASSES)
MODELS = ["RandomForest", "XGBoost", "BSAN"]
TARGET_ID, INJ_POS = 0xD0, [2, 5]
THRESHOLDS = [0.5, 0.7, 0.8, 0.9, 0.95, 0.99]
BURST_GAP = 1.0


def view(df, kind):
    d = df[base.BYTE_COLS + ["id"]].copy()
    m = d["id"].to_numpy() == TARGET_ID
    pos = INJ_POS if kind == "masked" else [p for p in range(8) if p not in INJ_POS] if kind == "injected_only" else []
    for p in pos:
        d.loc[m, f"d{p}"] = 0
    return base.frame_features(d)


def alarm_stats(df, flag_fp, meta):
    """False-alarm structure for a boolean mask of false positives over all frames."""
    f = df.loc[flag_fp, ["capture", "elapsed", "id"]].sort_values(["capture", "elapsed"])
    gaps = f.groupby("capture")["elapsed"].diff()
    bursts = int((gaps.isna() | (gaps > BURST_GAP)).sum())
    inside = 0
    for cap, g in f.groupby("capture"):
        iv = meta[cap]["injection_interval"]
        inside += int(g["elapsed"].between(*iv).sum())
    per_cap = f["capture"].value_counts()
    return dict(False_Alarms=len(f), Bursts=bursts, FA_on_0xd0=int((f["id"] == TARGET_ID).sum()),
                FA_Inside_Injection_Interval=inside,
                FA_Coolant_Capture=int(per_cap.get("max_engine_coolant_temp_attack_masquerade", 0)),
                FA_Top2_Captures_Share=float(per_cap.iloc[:2].sum() / max(len(f), 1)))


def make_figure(out):
    """Recall on novel-signature frames versus FPR on the capped test set (P4), learned models and byte-value rules."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cv = pd.read_csv(out / "supp_road_controls_curve.csv")
    bv = pd.read_csv(out / "supp_road_rules_full_p4.csv")
    bv = bv[(bv["Training"] == "capped") & bv["Rule"].str.startswith("BV k=")]
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    for m, col in zip(MODELS, ["#1b6ca8", "#d1495b", "#66a182"]):
        g = cv[cv["Model"] == m].sort_values("Threshold", ascending=False)
        ax.plot(100 * g["Capped_FPR"], g["Capped_Recall_Novel"], color=col, label=m)
    ax.plot(100 * bv["Benign_FPR"], bv["Recall_Novel_Signature"], "ks--", ms=4, label="Byte-Value-Lookup ($k$ votes; $k$=1, 2 at right)")
    for _, r in bv.iterrows():
        if r["Rule"] in ("BV k=1", "BV k=2"):
            continue
        ax.annotate(r["Rule"].replace("BV ", ""), (100 * r["Benign_FPR"], r["Recall_Novel_Signature"]),
                    fontsize=6, xytext=(3, -8), textcoords="offset points")
    ax.set_xscale("symlog", linthresh=0.1)
    ax.set_xlim(0, 10)
    ax.set_xlabel("Benign false-positive rate (%), capped test set")
    ax.set_ylabel("Recall on novel-signature attack frames")
    ax.legend(fontsize=7, loc="upper left")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(base.FIG_DIR / "fig_road_operating.png", dpi=300)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--figure-only", action="store_true", help="redraw the figure from saved results")
    args = ap.parse_args()
    if args.figure_only:
        return make_figure(base.OUT_DIR)
    torch.set_num_threads(6)
    base.CIC_CLASSES, base.N_CLS = CLASSES, NC
    seeds = [300, 301, 302]
    if args.quick:
        base.CFG.update(epochs=2)
        seeds = [300]
    out = base.OUT_DIR
    sys.stdout = base.Tee(out / f"run_log_supp_road_controls{'_quick' if args.quick else ''}.txt")
    t0 = time.time()
    meta = json.loads((rp.ROAD_DIR / "capture_metadata.json").read_text())

    df = rp.load_road()
    df = df[df["attack_type"].isin(CLASSES)].reset_index(drop=True)
    df["label_idx"] = df["attack_type"].map({c: i for i, c in enumerate(CLASSES)}).astype(np.int64)
    rng = np.random.default_rng(0)
    parts = []
    for c in range(NC):
        idx = np.where(df["label_idx"].to_numpy() == c)[0]
        n = rp.SUB["benign"] if c == 0 else min(rp.SUB["attack_cap"], len(idx))
        parts.append(rng.choice(idx, size=n, replace=False))
    gsub = np.concatenate(parts)
    y_all = df["label_idx"].to_numpy()
    cap_all = df["capture_idx"].to_numpy()
    sig_all = base.signature_ids(df)
    ys, caps, sigs = y_all[gsub], cap_all[gsub], sig_all[gsub]
    folds = sorted(np.unique(caps))
    seen = np.zeros(len(gsub), bool)
    for k in folds:
        te = caps == k
        tr_s = set(sigs[caps != k])
        seen[te] = np.array([x in tr_s for x in sigs[te]])
    ben_d0 = df.loc[(y_all == 0) & (df["id"] == TARGET_ID).to_numpy()]
    print(f"Frames {len(df)}; subsample {len(gsub)}; benign 0xd0 frames {len(ben_d0)}; "
          f"with byte2=0x0C {int((ben_d0.d2 == 0x0C).sum())}, byte2=0x04 {int((ben_d0.d2 == 0x04).sum())}")

    # ------------------------------------------------------------ C1 + C3 (+ scores for C2)
    rows, fold_rows, scores = [], [], {}
    for kind in ["original", "masked", "injected_only"]:
        X_all = view(df, kind)
        for m in MODELS:
            for s in seeds:
                score, argd = np.zeros(len(df)), np.zeros(len(df), bool)
                for k in folds:
                    tr = gsub[caps != k]
                    test_all = np.where(cap_all == k)[0]
                    p = base.build_and_predict(m, X_all[tr], y_all[tr], X_all[test_all], s * 100 + int(k))
                    score[test_all] = 1.0 - p[:, 0]
                    argd[test_all] = p.argmax(1) > 0
                    if kind == "original":
                        yk, pk = y_all[test_all], argd[test_all]
                        te_sub = np.isin(test_all, gsub)
                        fold_rows.append(dict(Model=m, Seed=s, Fold=k, Natural_Recall=float(pk[yk > 0].mean()),
                                              Natural_FPR=float(pk[yk == 0].mean()),
                                              Capped_Recall=float(pk[te_sub & (yk > 0)].mean()),
                                              Capped_FPR=float(pk[te_sub & (yk == 0)].mean())))
                if kind == "original":
                    scores.setdefault(m, {})[s] = (score, argd)
                r = dict(View=kind, Model=m, Seed=s)
                det_sub = argd[gsub]
                for c in range(1, NC):
                    mc = ys == c
                    r[f"Recall_{CLASSES[c]}"] = float(det_sub[mc].mean())
                r["Capped_Recall"] = float(det_sub[ys > 0].mean())
                r["Capped_Recall_Novel"] = float(det_sub[(ys > 0) & ~seen].mean())
                r["Capped_FPR"] = float(det_sub[ys == 0].mean())
                det = argd
                r["Natural_Recall"] = float(det[y_all > 0].mean())
                r["Natural_FPR"] = float(det[y_all == 0].mean())
                r["False_Alarms"] = int((det & (y_all == 0)).sum())
                rows.append(r)
                print(f"  [{kind:13s}] {m:12s} seed {s}: " + " ".join(
                    f"{CLASSES[c][:8]} {r[f'Recall_{CLASSES[c]}']:.3f}" for c in range(1, NC))
                    + f" | capped FPR {r['Capped_FPR']:.4f} natural FPR {r['Natural_FPR']:.4f}", flush=True)
    c1 = pd.DataFrame(rows)
    c1.to_csv(out / "supp_road_controls_bytes_per_seed.csv", index=False)
    c1s = c1.drop(columns="Seed").groupby(["View", "Model"], sort=False).agg(["mean", "std"])
    c1s.columns = [f"{x}_{y}" for x, y in c1s.columns]
    c1s.to_csv(out / "supp_road_controls_bytes.csv")
    fr = pd.DataFrame(fold_rows)
    fr.to_csv(out / "supp_road_controls_per_capture.csv", index=False)
    print(fr.groupby(["Model", "Fold"])[["Natural_Recall", "Natural_FPR", "Capped_Recall", "Capped_FPR"]].mean().to_string())

    # ------------------------------------------------------------ C2 operating points
    op = []
    for m in MODELS:
        for s, (score, argd) in scores[m].items():
            for t in ["argmax"] + THRESHOLDS:
                det = argd if t == "argmax" else score >= t
                det_sub = det[gsub]
                fp = det & (y_all == 0)
                op.append(dict(Model=m, Training="capped", Seed=s, Threshold=t,
                               Capped_Recall=float(det_sub[ys > 0].mean()),
                               Capped_Recall_Seen=float(det_sub[(ys > 0) & seen].mean()),
                               Capped_Recall_Novel=float(det_sub[(ys > 0) & ~seen].mean()),
                               Capped_FPR=float(det_sub[ys == 0].mean()),
                               Natural_Recall=float(det[y_all > 0].mean()), Natural_FPR=float(fp.sum() / (y_all == 0).sum()),
                               Precision=float((det & (y_all > 0)).sum() / max(det.sum(), 1)),
                               **alarm_stats(df, fp, meta)))
            print(f"  operating points {m} seed {s} done", flush=True)
    # dense curve on the capped test set (for the figure and the matched-FPR comparison)
    curve = []
    grid = np.unique(np.concatenate([np.linspace(0, 1, 201), 1 - np.logspace(-4, -1, 40)]))
    for m in MODELS:
        sc = np.mean([v[0][gsub] for v in scores[m].values()], axis=0)  # seed-averaged score
        for t in grid:
            d = sc >= t
            curve.append(dict(Model=m, Threshold=t, Capped_FPR=float(d[ys == 0].mean()),
                              Capped_Recall=float(d[ys > 0].mean()),
                              Capped_Recall_Novel=float(d[(ys > 0) & ~seen].mean())))
    pd.DataFrame(curve).to_csv(out / "supp_road_controls_curve.csv", index=False)

    # Random Forest trained on every frame of the training captures
    X_all = view(df, "original")
    score, argd = np.zeros(len(df)), np.zeros(len(df), bool)
    for k in folds:
        tr = np.where(cap_all != k)[0]
        test_all = np.where(cap_all == k)[0]
        p = base.build_and_predict("RandomForest", X_all[tr], y_all[tr], X_all[test_all], 300 * 100 + int(k))
        score[test_all] = 1.0 - p[:, 0]
        argd[test_all] = p.argmax(1) > 0
        print(f"  RF all-frames fold {k} done ({(time.time() - t0) / 60:.1f} min)", flush=True)
    seen_full = np.zeros(len(gsub), bool)
    for k in folds:
        te = caps == k
        tr_s = set(sig_all[cap_all != k])
        seen_full[te] = np.array([x in tr_s for x in sigs[te]])
    for t in ["argmax"] + THRESHOLDS:
        det = argd if t == "argmax" else score >= t
        det_sub = det[gsub]
        fp = det & (y_all == 0)
        op.append(dict(Model="RandomForest", Training="all frames", Seed=300, Threshold=t,
                       Capped_Recall=float(det_sub[ys > 0].mean()),
                       Capped_Recall_Seen=float(det_sub[(ys > 0) & seen_full].mean()),
                       Capped_Recall_Novel=float(det_sub[(ys > 0) & ~seen_full].mean()),
                       Capped_FPR=float(det_sub[ys == 0].mean()),
                       Natural_Recall=float(det[y_all > 0].mean()), Natural_FPR=float(fp.sum() / (y_all == 0).sum()),
                       Precision=float((det & (y_all > 0)).sum() / max(det.sum(), 1)), **alarm_stats(df, fp, meta)))
    opd = pd.DataFrame(op)
    opd.to_csv(out / "supp_road_controls_operating_per_seed.csv", index=False)
    opd["Threshold"] = opd["Threshold"].astype(str)
    ops = opd.drop(columns="Seed").groupby(["Model", "Training", "Threshold"], sort=False).mean()
    ops.to_csv(out / "supp_road_controls_operating.csv")
    print(ops.to_string())

    make_figure(out)
    print(f"\nRuntime {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
