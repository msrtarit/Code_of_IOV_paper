"""
Supplementary ROAD analyses (revision of the JISA manuscript). Uses the same captures, labels, class-capped
subsample (seed 0) and model settings as road_pipeline.py.

  T1  Capture-held-out split (P4), per fold k: train on the capped subsample of captures != k.
      a) Capped test set (the Table 3 setting): share of test attack frames whose exact (ID + payload)
         signature also occurs in the training data, and attack recall on frames with a seen versus a
         novel signature.
      b) Natural prevalence: the same trained models score every frame of the held-out captures.
         Reports recall, benign FPR, precision, false alarms and false alarms per hour of traffic.
  T2  Leave-one-attack-out within P4: the held-out attack class is absent from training (all captures)
      and the test set holds the held-out captures' benign frames and that class's frames.
  Baselines added to Signature-Lookup and ID-Lookup:
      Byte-Value-Lookup  majority label of each (ID, byte position, byte value) in training; a frame is
                         assigned the attack class with most byte votes, else benign.
      Benign-Range       trained on benign frames only: a frame is an attack if its ID never occurs in
                         benign training traffic or any byte lies outside that ID's benign min-max range.
      ID-Lookup (uncapped) ID-Lookup trained on all frames of the training captures (natural prevalence).

Writes results/supp_road_*.csv.  Run:  python road_supplement.py [--quick]
"""
import argparse
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score

import iov_ids_pipeline as base
import road_pipeline as rp

CLASSES = rp.CLASSES
NC = len(CLASSES)
LEARNED = ["RandomForest", "XGBoost", "BSAN"]
RULES = ["Signature-Lookup", "ID-Lookup", "Byte-Value-Lookup", "Benign-Range"]


def predict_proba_batched(model, X, bs=65536):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            out.append(F.softmax(base._logits(model, torch.tensor(X[i:i + bs])), dim=-1).numpy())
    return np.concatenate(out) if out else np.zeros((0, NC))


base.predict_proba_nn = predict_proba_batched  # build_and_predict looks the name up at call time


# ---------------------------------------------------------------------------- rule baselines
def _key_frame(X):
    return pd.DataFrame(X[:, :9].astype(np.int64), columns=["id"] + base.BYTE_COLS)


def sig_lookup(Xtr, ytr, Xte):
    k = _key_frame(Xtr).assign(y=ytr)
    lut = (k.groupby(list(k.columns[:9]) + ["y"]).size().rename("n").reset_index()
           .sort_values("n", ascending=False).drop_duplicates(list(k.columns[:9])))
    return _key_frame(Xte).merge(lut, how="left", on=list(k.columns[:9]))["y"].fillna(0).to_numpy(int)


def id_lookup(Xtr, ytr, Xte):
    k = pd.DataFrame({"id": Xtr[:, 0].astype(np.int64), "y": ytr})
    lut = (k.groupby(["id", "y"]).size().rename("n").reset_index().sort_values("n", ascending=False)
           .drop_duplicates("id").set_index("id")["y"])
    return pd.Series(Xte[:, 0].astype(np.int64)).map(lut).fillna(0).to_numpy(int)


def byte_value_lookup(Xtr, ytr, Xte):
    n = len(Xtr)
    long = pd.DataFrame({"id": np.repeat(Xtr[:, 0].astype(np.int64), 8), "pos": np.tile(np.arange(8), n),
                         "val": Xtr[:, 1:9].astype(np.int64).ravel(), "y": np.repeat(ytr, 8)})
    lut = (long.groupby(["id", "pos", "val", "y"]).size().rename("n").reset_index()
           .sort_values("n", ascending=False).drop_duplicates(["id", "pos", "val"]))
    m = len(Xte)
    q = pd.DataFrame({"id": np.repeat(Xte[:, 0].astype(np.int64), 8), "pos": np.tile(np.arange(8), m),
                      "val": Xte[:, 1:9].astype(np.int64).ravel()})
    lab = q.merge(lut[["id", "pos", "val", "y"]], how="left", on=["id", "pos", "val"])["y"].fillna(0)
    L = lab.to_numpy(int).reshape(m, 8)
    votes = np.stack([(L == c).sum(1) for c in range(NC)], 1)
    votes[:, 0] = 0
    pred = votes.argmax(1)
    pred[votes.max(1) == 0] = 0
    return pred


def benign_range(Xtr, ytr, Xte):
    b = _key_frame(Xtr[ytr == 0])
    rng = b.groupby("id")[base.BYTE_COLS].agg(["min", "max"])
    lo = rng.xs("min", axis=1, level=1)
    hi = rng.xs("max", axis=1, level=1)
    ids = Xte[:, 0].astype(np.int64)
    B = Xte[:, 1:9].astype(np.int64)
    known = np.isin(ids, lo.index.to_numpy())
    LO = lo.reindex(ids).to_numpy()
    HI = hi.reindex(ids).to_numpy()
    out = np.zeros(len(ids), dtype=bool)
    out[~known] = True
    kk = known
    out[kk] = ((B[kk] < LO[kk]) | (B[kk] > HI[kk])).any(1)
    # class for flagged frames: majority attack class of the ID among training attack frames, else Fuzzing
    a = pd.DataFrame({"id": Xtr[ytr > 0, 0].astype(np.int64), "y": ytr[ytr > 0]})
    lut = (a.groupby(["id", "y"]).size().rename("n").reset_index().sort_values("n", ascending=False)
           .drop_duplicates("id").set_index("id")["y"])
    fuzz = CLASSES.index("Fuzzing")
    cls = pd.Series(ids).map(lut).fillna(fuzz).to_numpy(int)
    return np.where(out, cls, 0)


RULE_FN = {"Signature-Lookup": sig_lookup, "ID-Lookup": id_lookup,
           "Byte-Value-Lookup": byte_value_lookup, "Benign-Range": benign_range}


def predict(model, Xtr, ytr, Xte, seed):
    if model in RULE_FN:
        return RULE_FN[model](Xtr, ytr, Xte)
    return base.build_and_predict(model, Xtr, ytr, Xte, seed).argmax(1)


# ---------------------------------------------------------------------------- metrics
def detect_metrics(y, pred):
    yb, pb = y > 0, pred > 0
    tp, fp = int((yb & pb).sum()), int((~yb & pb).sum())
    fn, tn = int((yb & ~pb).sum()), int((~yb & ~pb).sum())
    return dict(TP=tp, FP=fp, FN=fn, TN=tn, Attack_Recall=tp / max(tp + fn, 1), Benign_FPR=fp / max(fp + tn, 1),
                Precision=tp / (tp + fp) if tp + fp else float("nan"),
                Attack_F1=2 * tp / max(2 * tp + fp + fn, 1),
                Macro_F1=f1_score(y, pred, labels=list(range(NC)), average="macro", zero_division=0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(6)
    base.CIC_CLASSES, base.N_CLS = CLASSES, NC
    seeds = [300, 301, 302]
    if args.quick:
        base.CFG.update(epochs=2)
        seeds = [300]
    out = base.OUT_DIR
    sys.stdout = base.Tee(out / f"run_log_supp_road{'_quick' if args.quick else ''}.txt")
    t0 = time.time()

    df = rp.load_road()
    df = df[df["attack_type"].isin(CLASSES)].reset_index(drop=True)
    df["label_idx"] = df["attack_type"].map({c: i for i, c in enumerate(CLASSES)}).astype(np.int64)
    # identical capped subsample to road_pipeline.py
    rng = np.random.default_rng(0)
    parts = []
    for c in range(NC):
        idx = np.where(df["label_idx"].to_numpy() == c)[0]
        n = rp.SUB["benign"] if c == 0 else min(rp.SUB["attack_cap"], len(idx))
        parts.append(rng.choice(idx, size=n, replace=False))
    gsub = np.concatenate(parts)
    X_all = base.frame_features(df)
    y_all = df["label_idx"].to_numpy()
    cap_all = df["capture_idx"].to_numpy()
    sig_all = base.signature_ids(df)
    ys, caps, sigs = y_all[gsub], cap_all[gsub], sig_all[gsub]
    dur = df.groupby("capture")["t"].agg(lambda s: s.max() - s.min())
    hours = float(dur.sum()) / 3600
    print(f"Frames {len(df)}; attack prevalence {np.mean(y_all > 0):.4f}; traffic {hours:.3f} h over "
          f"{df['capture'].nunique()} captures; subsample {len(gsub)}")

    # ------------------------------------------------------------ T1
    print("\n=== T1 P4 overlap, novel-signature recall and natural prevalence ===")
    models = RULES + ["ID-Lookup (uncapped)"] + LEARNED
    folds = sorted(np.unique(caps))
    ov_rows = []
    for k in folds:
        tr_s = set(sigs[caps != k])
        te = (caps == k) & (ys > 0)
        seen = np.array([s in tr_s for s in sigs[te]])
        for c in range(1, NC):
            mc = ys[te] == c
            ov_rows.append(dict(Fold=k, Class=CLASSES[c], Test_Attack_Frames=int(mc.sum()),
                                Seen_In_Training=int(seen[mc].sum())))
    ov = pd.DataFrame(ov_rows)
    ovc = ov.groupby("Class", sort=False)[["Test_Attack_Frames", "Seen_In_Training"]].sum()
    ovc.loc["All attacks"] = ovc.sum()
    ovc["Seen_Share"] = ovc["Seen_In_Training"] / ovc["Test_Attack_Frames"]
    ovc.to_csv(out / "supp_road_p4_overlap.csv")
    print(ovc.to_string())

    capped_rows, nat_rows = [], []
    for m in models:
        for si, s in enumerate(seeds if m in LEARNED else seeds[:1]):
            pred_sub = np.zeros(len(gsub), dtype=int)
            pred_all = np.full(len(df), -1)
            seen_flag = np.zeros(len(gsub), dtype=bool)
            for k in folds:
                tr = np.where(caps != k)[0]
                Xtr, ytr = X_all[gsub[tr]], ys[tr]
                if m == "ID-Lookup (uncapped)":
                    full_tr = cap_all != k
                    Xtr, ytr = X_all[full_tr], y_all[full_tr]
                test_all = np.where(cap_all == k)[0]
                p = predict(m.replace(" (uncapped)", ""), Xtr, ytr, X_all[test_all], s * 100 + int(k))
                pred_all[test_all] = p
                te = np.where(caps == k)[0]
                pred_sub[te] = pred_all[gsub[te]]
                tr_s = set(sigs[tr])
                seen_flag[te] = np.array([x in tr_s for x in sigs[te]])
            d = detect_metrics(ys, pred_sub)
            atk = ys > 0
            d["Recall_Seen_Signature"] = float((pred_sub[atk & seen_flag] > 0).mean())
            d["Recall_Novel_Signature"] = float((pred_sub[atk & ~seen_flag] > 0).mean())
            for c in range(1, NC):
                mc = (ys == c) & ~seen_flag
                d[f"Novel_Recall_{CLASSES[c]}"] = float((pred_sub[mc] > 0).mean()) if mc.any() else float("nan")
            capped_rows.append(dict(Model=m, Seed=s, **d))
            n = detect_metrics(y_all, pred_all)
            n["False_Alarms_per_Hour"] = n["FP"] / hours
            nat_rows.append(dict(Model=m, Seed=s, **n))
            print(f"  {m:22s} seed {s}: capped recall {d['Attack_Recall']:.3f} (seen {d['Recall_Seen_Signature']:.3f}, "
                  f"novel {d['Recall_Novel_Signature']:.3f}) FPR {d['Benign_FPR']:.4f} | natural precision "
                  f"{n['Precision']:.3f} FPR {n['Benign_FPR']:.4f} FA/h {n['False_Alarms_per_Hour']:.0f}", flush=True)
    cap_df, nat_df = pd.DataFrame(capped_rows), pd.DataFrame(nat_rows)
    cap_df.to_csv(out / "supp_road_p4_capped_per_seed.csv", index=False)
    nat_df.to_csv(out / "supp_road_p4_natural_per_seed.csv", index=False)
    agg = lambda d: d.drop(columns="Seed").groupby("Model", sort=False).agg(["mean", "std"])
    for name, d in [("capped", cap_df), ("natural", nat_df)]:
        a = agg(d)
        a.columns = [f"{x}_{y}" for x, y in a.columns]
        a.to_csv(out / f"supp_road_p4_{name}.csv")

    # ------------------------------------------------------------ T2
    print("\n=== T2 Leave-one-attack-out within P4 ===")
    loao = []
    for h in range(1, NC):
        for m in RULES + LEARNED:
            for s in (seeds if m in LEARNED else seeds[:1]):
                tp = fn = fp = tn = 0
                for k in folds:
                    tr = np.where((caps != k) & (ys != h))[0]
                    te = np.where((caps == k) & np.isin(ys, [0, h]))[0]
                    p = predict(m, X_all[gsub[tr]], ys[tr], X_all[gsub[te]], s * 100 + int(k)) > 0
                    yb = ys[te] > 0
                    tp += int((p & yb).sum()); fn += int((~p & yb).sum())
                    fp += int((p & ~yb).sum()); tn += int((~p & ~yb).sum())
                loao.append(dict(Held_Out=CLASSES[h], Model=m, Seed=s, Recall_Unseen_Attack=tp / max(tp + fn, 1),
                                 Benign_FPR=fp / max(fp + tn, 1)))
                print(f"  held-out {CLASSES[h]:16s} {m:18s} seed {s}: recall {loao[-1]['Recall_Unseen_Attack']:.3f} "
                      f"FPR {loao[-1]['Benign_FPR']:.4f}", flush=True)
    lo = pd.DataFrame(loao)
    lo.to_csv(out / "supp_road_loao_per_seed.csv", index=False)
    los = lo.groupby(["Held_Out", "Model"], sort=False)[["Recall_Unseen_Attack", "Benign_FPR"]].agg(["mean", "std"])
    los.columns = [f"{x}_{y}" for x, y in los.columns]
    los.to_csv(out / "supp_road_loao.csv")
    print(los.to_string())
    print(f"\nRuntime {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
