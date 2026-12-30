"""
Supplementary analyses on CICIoV2024 / Car-Hacking (revision of the JISA manuscript).

  S1  Re-runs the E2 model comparison (same seeds, folds and settings as iov_ids_pipeline.py) and keeps
      fold-level macro-F1 as well as attack F1. Tests every pair against ID-Lookup and against BSAN with
      the Nadeau-Bengio corrected t-test and the Wilcoxon signed-rank test, with Holm correction within
      each family. Also checks that the re-run reproduces results/e2_pooled_per_repeat.csv.
  S2  Cross-vehicle diagnostic: for the Ford-trained BSAN with the identifier (E4 settings), records which
      of the three fixed Car-Hacking injections (DoS 0x000, RPM 0x316, Gear 0x43f) each seed flags and
      the predicted class.
  S3  Precision and false alarms at the natural CICIoV2024 class prevalence, from the E2 recall and FPR.

Writes results/supp_cic_*.csv.  Run:  python cic_supplement.py
"""
import sys
import time

import numpy as np
import pandas as pd
import torch
from scipy import stats
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

import iov_ids_pipeline as base
from iov_ids_pipeline import (BSAN, CFG, IDX_BYTES, IDX_ID, IDX_STATS, N_CLS, OUT_DIR, corrected_ttest,
                              predict_proba_nn, train_nn)


def holm(p):
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        adj[i] = running
    return adj


def main():
    torch.set_num_threads(8)
    sys.stdout = base.Tee(OUT_DIR / "run_log_supp_cic.txt")
    t0 = time.time()
    df_raw, df_dedup = base.load_ciciov2024()
    car_raw, car_dedup = base.load_car_hacking(CFG["car_rows_per_file"])
    X_dd, y_dd = base.frame_features(df_dedup), df_dedup["label_idx"].to_numpy()
    X_car = base.frame_features(car_dedup)
    rng = np.random.default_rng(2024)
    perm = rng.permutation(len(X_car))
    kia_adapt = perm[: len(perm) // 2]

    # ---------------------------------------------------------------- S1
    print("=== S1 E2 re-run with fold-level macro-F1 ===")
    models = ["Signature-Lookup", "ID-Lookup", "RandomForest", "XGBoost", "MLP", "1D-CNN", "LSTM",
              "Self-Attention", "BSAN", "GRL-BSAN"]
    pooled, _, oof = base.run_cv(X_dd, y_dd, models, CFG["repeats"], 1000, Xt_unl=X_car[kia_adapt], tag="S1")
    fold_rows = []
    for r in range(CFG["repeats"]):
        splits = list(StratifiedKFold(5, shuffle=True, random_state=1000 + r).split(X_dd, y_dd))
        for m in models:
            for k, (tr, te) in enumerate(splits):
                p = oof[(m, r)][te]
                fold_rows.append(dict(Model=m, Repeat=r, Fold=k, n_train=len(tr), n_test=len(te),
                                      Macro_F1=f1_score(y_dd[te], p, labels=list(range(N_CLS)), average="macro",
                                                        zero_division=0),
                                      Attack_F1=base.fold_attack_f1(y_dd[te], p)))
    folds = pd.DataFrame(fold_rows)
    folds.to_csv(OUT_DIR / "supp_cic_fold_scores.csv", index=False)
    old = pd.read_csv(OUT_DIR / "e2_pooled_per_repeat.csv")
    chk = pooled.merge(old, on=["Model", "Repeat"], suffixes=("", "_old"))
    print("Max |macro-F1 difference| versus the released E2 run:",
          float((chk["Macro_F1"] - chk["Macro_F1_old"]).abs().max()))

    n_tr, n_te = int(folds["n_train"].mean()), int(folds["n_test"].mean())
    rows = []
    for ref in ["ID-Lookup", "BSAN"]:
        for metric in ["Macro_F1", "Attack_F1"]:
            fam = []
            a = folds[folds.Model == ref].sort_values(["Repeat", "Fold"])[metric].to_numpy()
            for m in models:
                if m == ref:
                    continue
                b = folds[folds.Model == m].sort_values(["Repeat", "Fold"])[metric].to_numpy()
                t, p = corrected_ttest(a, b, n_tr, n_te)
                try:
                    wp = stats.wilcoxon(a, b).pvalue
                except ValueError:
                    wp = 1.0
                fam.append(dict(Reference=ref, Metric=metric, Other=m, Mean_Diff=float(np.mean(a - b)),
                                Corrected_t=t, Corrected_p=p, Wilcoxon_p=wp, n_folds=len(a)))
            fam = pd.DataFrame(fam)
            fam["Corrected_p_Holm"] = holm(fam["Corrected_p"])
            fam["Wilcoxon_p_Holm"] = holm(fam["Wilcoxon_p"])
            rows.append(fam)
    sig = pd.concat(rows)
    sig.to_csv(OUT_DIR / "supp_cic_significance_holm.csv", index=False)
    print(sig.to_string(index=False))

    # ---------------------------------------------------------------- S2
    print("\n=== S2 Which fixed Car-Hacking injection does the Ford-trained BSAN (with ID) flag? ===")
    atk_all = car_dedup["attack_type"].to_numpy()
    fixed = np.where(np.isin(atk_all, ["DoS", "RPM", "Gear"]))[0]
    idx = IDX_ID + IDX_BYTES + IDX_STATS
    Xk_a = X_car[kia_adapt]
    diag = []
    for r in range(CFG["repeats"]):
        seed = 5000 + r
        sc_s = StandardScaler().fit(X_dd[:, idx])
        sc_t = StandardScaler().fit(Xk_a[:, idx])
        m = train_nn(BSAN(len(idx), N_CLS, CFG["d_model"], CFG["n_heads"], CFG["n_layers"], CFG["dropout"]),
                     sc_s.transform(X_dd[:, idx]).astype(np.float32), y_dd, N_CLS, True, seed)
        pr = predict_proba_nn(m, sc_t.transform(X_car[fixed][:, idx]).astype(np.float32))
        for j, i in enumerate(fixed):
            diag.append(dict(Repeat=r, Injection=atk_all[i], CAN_ID=hex(int(car_dedup["id"].iloc[i])),
                             Payload=" ".join(f"{int(v):02x}" for v in car_dedup[base.BYTE_COLS].iloc[i]),
                             Pred_Class=base.CIC_CLASSES[int(pr[j].argmax())], P_Benign=float(pr[j, 0]),
                             Flagged=bool(pr[j].argmax() > 0)))
    diag = pd.DataFrame(diag)
    diag.to_csv(OUT_DIR / "supp_cic_fixed_injections.csv", index=False)
    print(diag.to_string(index=False))
    # sanity: the stored E4 count
    print("Flagged per repeat:", diag.groupby("Repeat")["Flagged"].sum().tolist())

    # ---------------------------------------------------------------- S3
    print("\n=== S3 Precision at natural CICIoV2024 prevalence (E2, P3) ===")
    n_ben = int((df_raw["label_idx"] == 0).sum())
    n_atk = int((df_raw["label_idx"] > 0).sum())
    e2 = pd.read_csv(OUT_DIR / "e2_model_comparison.csv")
    prev = []
    for _, row in e2.iterrows():
        tp, fp = row["Attack_Recall_Mean"] * n_atk, row["Benign_FPR_Mean"] * n_ben
        prev.append(dict(Model=row["Model"], Attack_Recall=row["Attack_Recall_Mean"],
                         Benign_FPR=row["Benign_FPR_Mean"], Expected_False_Alarms=fp,
                         Precision_Natural=tp / (tp + fp) if tp + fp > 0 else float("nan")))
    prev = pd.DataFrame(prev)
    prev.to_csv(OUT_DIR / "supp_cic_natural_prevalence.csv", index=False)
    print(f"Raw frames: {n_ben} benign, {n_atk} attack (prevalence {n_atk / (n_ben + n_atk):.4f})")
    print(prev.to_string(index=False))
    print(f"\nRuntime {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
