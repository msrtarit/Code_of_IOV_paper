# Reproducible experiments: CAN-bus IDS evaluation on CICIoV2024 and Car-Hacking

Every number, table and figure in the thesis (Chapters 4–6) and the paper is written by one script:

```
python iov_ids_pipeline.py --stage e1     # protocol study (E1)            } run both in parallel,
python iov_ids_pipeline.py --stage main   # audit, E2-E6 and their figures  } ~2 h on a Ryzen 7 5800H
python iov_ids_pipeline.py                # or everything in one process
python iov_ids_pipeline.py --quick        # smoke test, a few minutes, numbers NOT for reporting
python make_diagrams.py                   # schematic pipeline / architecture figures
python audit_extra.py                     # supplementary audit (comparison with Le & Alsmadi 2026)
python road_pipeline.py                   # ROAD replication (needs dataset/ROAD/extracted, see below)
python road_supplement.py                 # ROAD: P4 overlap, byte-value / benign-range baselines,
                                          #   natural prevalence, leave-one-attack-out
python cic_supplement.py                  # CICIoV2024: fold-level macro-F1 tests with Holm correction,
                                          #   fixed-injection diagnostic for the transfer test
python road_rules_full.py                 # ROAD: byte-value rule variants (vote threshold, strict majority),
                                          #   rules trained on all frames, label check (30 s)
python cic_holm_table.py                  # Holm-adjusted p-values for the E2 significance table
python road_controls.py                   # ROAD controls: injected bytes hidden / kept alone, operating points,
                                          #   alarm bursts, per-capture spread, RF trained on all frames (~1 h)
```

Install the pinned environment first: `pip install -r requirements.txt` (Python 3.14 was used).

## Data

Place the datasets as follows (not redistributed here):

```
dataset/CICIoV2024/decimal/decimal_{benign,DoS,spoofing-GAS,spoofing-RPM,spoofing-SPEED,spoofing-STEERING_WHEEL}.csv
dataset/Car-Hacking_Dataset/{DoS,RPM,gear,Fuzzy}_dataset.csv
```

The run log prints a SHA-256 prefix of the loaded CICIoV2024 frames so a reader can confirm they used the same data.

## Outputs (`results/`)

| File | Content |
|---|---|
| `run_log_<stage>.txt` | Full console log of each run, including config and environment |
| `e0_dataset_audit.csv`, `e0_attack_can_ids.csv`, `e0_supplementary_audit.csv` | Raw frames vs unique signatures per class; CAN IDs used by each attack and whether benign traffic uses them |
| `e1_protocol_comparison.csv`, `e1_overlap.json` | Same models under P1 random split / P2 signature-grouped split / P3 deduplicated CV |
| `e2_model_comparison.csv`, `e2_pooled_per_repeat.csv`, `e2_fold_scores.csv` | Model comparison on deduplicated data, repeated stratified 5-fold CV |
| `e2_significance.csv`, `e2_bootstrap_ci.csv`, `e2_bsan_confusion_summed.csv` | Corrected resampled t-test, Wilcoxon, bootstrap CIs, confusion matrix |
| `e3_ablation.csv` | Feature-group and loss ablation |
| `e4_cross_vehicle*.csv`, `e4_significance.csv`, `e4_hyundai_split.json`, `e4_grl_training_history.csv` | Ford → Hyundai transfer |
| `e5_xai_consistency.csv`, `e5_cls_attention_by_class.csv` | SHAP/LIME attribution consistency vs chance |
| `e6_efficiency.json` | Parameters, size, CPU latency, throughput |
| `road_r0_*.csv`, `road_r1_*.csv` | ROAD audit and protocol study |
| `supp_road_p4_overlap.csv`, `supp_road_p4_capped*.csv`, `supp_road_p4_natural*.csv` | ROAD P4: test frames seen in training, recall on seen/novel signatures, scores at natural prevalence |
| `supp_road_loao*.csv` | ROAD leave-one-attack-out within P4 |
| `supp_cic_fold_scores.csv`, `supp_cic_significance_holm.csv` | E2 re-run with fold-level macro-F1; Holm-adjusted tests against ID-Lookup and BSAN |
| `supp_road_rules_full_*.csv`, `supp_road_label_check.csv` | ROAD rule variants and rules trained on all frames; label-rule check |
| `supp_road_controls_*.csv`, `fig_road_operating.png`, `supp_road_fuzz_0x6e0_check.csv` | ROAD control analyses (injected-byte control, operating points, per-capture results); fuzzing frames on 0x6e0 in the training sample |
| `e2_significance_holm.csv` | E2 significance tests with Holm-adjusted p-values |
| `supp_cic_fixed_injections.csv` | Which fixed Car-Hacking injection the Ford-trained BSAN flags |
| `figures/*.png` | All figures used in the thesis |

## Protocol notes

* CICIoV2024 decimal files have no timestamps and are stored per class, so row order is not capture order. No sliding windows or cross-row features are used.
* All scalers are fit on training data only; the Hyundai scaler is fit on the unlabeled adaptation half only.
* Seeds are fixed per repeat and fold; CPU execution is used throughout.

`legacy/` holds the earlier pipeline (`grl_bsan_pipeline.py`) and its results. They are kept for the record only and must not be cited: that pipeline built sliding windows before the CV split (test windows shared frames with training windows).


## ROAD dataset

Download `road.zip` (556.7 MB, MD5 `cab184cfc2fe12c0834bc46188c0f330`, CC-BY-4.0) from
Zenodo record 10.5281/zenodo.10462796 and extract it to `dataset/ROAD/extracted/` so that
`dataset/ROAD/extracted/road/attacks/capture_metadata.json` exists. Cite Verma et al. (PLOS ONE, 2024).

`road_pipeline.py` uses the masquerade captures of the targeted attacks and the three fuzzing captures.
Frame labels come from the official metadata: injection interval, injected identifier and injected
byte pattern. It writes `road_r0_audit.csv`, `road_r0_attack_ids.csv`, `road_r1_protocols.csv`,
`road_r1_per_repeat.csv` and `figures/fig_road_protocols.png`. Protocol P4 trains on two captures of
every attack and tests on the third.

## License

The code is released under the MIT License (see `LICENSE`). The datasets keep their own licenses.

Neural models (MLP, CNN, LSTM, attention models) are seeded but not bit-reproducible across CPU thread settings; re-runs can differ slightly from the reported values. Lookup baselines and tree ensembles reproduce exactly.
