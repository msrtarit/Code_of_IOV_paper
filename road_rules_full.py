"""Round-2 supplement: ROAD lookup rules trained on all frames of the training captures.

Answers two reviewer points on road_supplement.py:
  * Byte-Value-Lookup there flags a frame if any byte value carries an attack-majority label (benign votes
    are ignored).  Here it is reported with a vote threshold k = 1..8 (k = 1 is the published rule) and as a
    strict-majority variant (attack class must out-vote the benign label among the frame's eight bytes).
  * Benign-Range and Byte-Value-Lookup were trained on the capped sample; here they are also trained on every
    frame of the training captures (natural prevalence), as ID-Lookup (uncapped) was.
Same captures, labels, capped sample, P4 folds and leave-one-attack-out design as road_supplement.py.
Also writes results/supp_road_label_check.csv: per masquerade capture, frames of the target identifier inside
the injection interval and how many of them the label rule leaves benign.
Writes results/supp_road_rules_full_p4.csv, supp_road_rules_full_natural.csv, supp_road_rules_full_loao.csv.
Run:  python road_rules_full.py
"""
import sys
import json
import time

import numpy as np
import pandas as pd

import iov_ids_pipeline as base
import road_pipeline as rp
import road_supplement as rs

CLASSES, NC = rs.CLASSES, rs.NC


def byte_votes(Xtr, ytr, Xte):
    """Per test frame: number of its 8 (ID, position, value) triples whose majority training label is c."""
    n = len(Xtr)
    long = pd.DataFrame({"id": np.repeat(Xtr[:, 0].astype(np.int64), 8), "pos": np.tile(np.arange(8), n),
                         "val": Xtr[:, 1:9].astype(np.int64).ravel(), "y": np.repeat(ytr, 8)})
    lut = (long.groupby(["id", "pos", "val", "y"]).size().rename("n").reset_index()
           .sort_values("n", ascending=False).drop_duplicates(["id", "pos", "val"]))
    m = len(Xte)
    q = pd.DataFrame({"id": np.repeat(Xte[:, 0].astype(np.int64), 8), "pos": np.tile(np.arange(8), m),
                      "val": Xte[:, 1:9].astype(np.int64).ravel()})
    lab = q.merge(lut[["id", "pos", "val", "y"]], how="left", on=["id", "pos", "val"])["y"].fillna(-1)
    L = lab.to_numpy(int).reshape(m, 8)
    return np.stack([(L == c).sum(1) for c in range(NC)], 1)


def bv_variants(Xtr, ytr, Xte):
    """dict name -> class prediction, for thresholds k=1..8 and the strict-majority rule."""
    V = byte_votes(Xtr, ytr, Xte)
    A = V.copy(); A[:, 0] = 0
    best, top = A.argmax(1), A.max(1)
    out = {f"BV k={k}": np.where(top >= k, best, 0) for k in range(1, 9)}
    out["BV strict majority"] = np.where(top > V[:, 0], best, 0)
    return out


def all_rules(Xtr, ytr, Xte):
    d = bv_variants(Xtr, ytr, Xte)
    d["Benign-Range"] = rs.benign_range(Xtr, ytr, Xte)
    return d


def main():
    out = base.OUT_DIR
    sys.stdout = base.Tee(out / "run_log_supp_road_rules_full.txt")
    t0 = time.time()
    df = rp.load_road()
    meta = json.loads((rp.ROAD_DIR / "capture_metadata.json").read_text())
    lc = []
    for cap, g in df.groupby("capture"):
        if "masquerade" not in cap:
            continue
        a, b = meta[cap]["injection_interval"]
        inside = g["elapsed"].between(a, b) & (g["id"] == int(meta[cap]["injection_id"], 16))
        lc.append(dict(Capture=cap, Target_ID_Frames_In_Interval=int(inside.sum()),
                       Labelled_Benign=int((inside & (g["attack_type"] == "BENIGN")).sum())))
    pd.DataFrame(lc).to_csv(out / "supp_road_label_check.csv", index=False)
    print(pd.DataFrame(lc).to_string(index=False))
    df = df[df["attack_type"].isin(CLASSES)].reset_index(drop=True)
    df["label_idx"] = df["attack_type"].map({c: i for i, c in enumerate(CLASSES)}).astype(np.int64)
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
    folds = sorted(np.unique(caps))
    print(f"Frames {len(df)}; subsample {len(gsub)}; folds {folds}")
    # fuzzing frames that carry the correlated-signal identifier 0x6e0 in each fold's capped training sample
    fz = [dict(Fold=k, Fuzzing_Frames_On_0x6e0=int(((caps != k) & (ys == CLASSES.index("Fuzzing"))
                                                    & (X_all[gsub, 0] == 0x6E0)).sum())) for k in folds]
    pd.DataFrame(fz).to_csv(out / "supp_road_fuzz_0x6e0_check.csv", index=False)
    print(pd.DataFrame(fz).to_string(index=False))

    # ---------------- P4: capped test (seen/novel) and natural prevalence
    p4, nat = [], []
    for train in ["capped", "full"]:
        preds_sub, preds_all, seen = {}, {}, np.zeros(len(gsub), bool)
        for k in folds:
            if train == "capped":
                tr = np.where(caps != k)[0]; Xtr, ytr = X_all[gsub[tr]], ys[tr]
            else:
                ftr = cap_all != k; Xtr, ytr = X_all[ftr], y_all[ftr]
            test_all = np.where(cap_all == k)[0]
            d = all_rules(Xtr, ytr, X_all[test_all])
            te = np.where(caps == k)[0]
            pos = pd.Series(np.arange(len(test_all)), index=test_all)
            # 'seen' = the signature occurs in the data this rule was trained on
            tr_s = set(sigs[caps != k]) if train == "capped" else set(sig_all[cap_all != k])
            seen[te] = np.array([x in tr_s for x in sigs[te]])
            for name, p in d.items():
                preds_all.setdefault(name, np.full(len(df), -1))[test_all] = p
                preds_sub.setdefault(name, np.zeros(len(gsub), int))[te] = p[pos.loc[gsub[te]].to_numpy()]
        atk = ys > 0
        for name in preds_sub:
            m = rs.detect_metrics(ys, preds_sub[name])
            m["Recall_Seen_Signature"] = float((preds_sub[name][atk & seen] > 0).mean())
            m["Recall_Novel_Signature"] = float((preds_sub[name][atk & ~seen] > 0).mean())
            p4.append(dict(Training=train, Rule=name, **m))
            n = rs.detect_metrics(y_all, preds_all[name])
            nat.append(dict(Training=train, Rule=name, **n))
            print(f"  [{train}] {name:20s} capped recall {m['Attack_Recall']:.3f} (seen {m['Recall_Seen_Signature']:.3f}, "
                  f"novel {m['Recall_Novel_Signature']:.3f}) FPR {m['Benign_FPR']:.4f} | natural recall "
                  f"{n['Attack_Recall']:.3f} FPR {n['Benign_FPR']:.4f} prec {n['Precision']:.3f} FA {n['FP']}", flush=True)
    pd.DataFrame(p4).to_csv(out / "supp_road_rules_full_p4.csv", index=False)
    pd.DataFrame(nat).to_csv(out / "supp_road_rules_full_natural.csv", index=False)

    # ---------------- leave-one-attack-out (test = capped held-out capture subset, as in road_supplement.py)
    lo = []
    for train in ["capped", "full"]:
        for h in range(1, NC):
            acc = {}
            for k in folds:
                if train == "capped":
                    tr = np.where((caps != k) & (ys != h))[0]; Xtr, ytr = X_all[gsub[tr]], ys[tr]
                else:
                    ftr = (cap_all != k) & (y_all != h); Xtr, ytr = X_all[ftr], y_all[ftr]
                te = np.where((caps == k) & np.isin(ys, [0, h]))[0]
                yb = ys[te] > 0
                for name, p in all_rules(Xtr, ytr, X_all[gsub[te]]).items():
                    a = acc.setdefault(name, [0, 0, 0, 0]); p = p > 0
                    a[0] += int((p & yb).sum()); a[1] += int((~p & yb).sum())
                    a[2] += int((p & ~yb).sum()); a[3] += int((~p & ~yb).sum())
            for name, (tp, fn, fp, tn) in acc.items():
                lo.append(dict(Training=train, Held_Out=CLASSES[h], Rule=name, Recall_Unseen_Attack=tp / max(tp + fn, 1),
                               Benign_FPR=fp / max(fp + tn, 1)))
                print(f"  [{train}] held-out {CLASSES[h]:16s} {name:20s} recall {lo[-1]['Recall_Unseen_Attack']:.3f} "
                      f"FPR {lo[-1]['Benign_FPR']:.4f}", flush=True)
    pd.DataFrame(lo).to_csv(out / "supp_road_rules_full_loao.csv", index=False)
    print(f"\nRuntime {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
