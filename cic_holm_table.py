"""Holm-adjusted p-values for the published E2 significance tests (Table tab:sig of the paper).
Reads results/e2_significance.csv (written by iov_ids_pipeline.py) and writes results/e2_significance_holm.csv.
Run:  python cic_holm_table.py
"""
import pandas as pd

import iov_ids_pipeline as base
from cic_supplement import holm

s = pd.read_csv(base.OUT_DIR / "e2_significance.csv")
s["Corrected_p_Holm"] = holm(s["Corrected_p"])
s["Wilcoxon_p_Holm"] = holm(s["Wilcoxon_p"])
s.to_csv(base.OUT_DIR / "e2_significance_holm.csv", index=False)
print(s[["Comparison", "Corrected_p", "Corrected_p_Holm", "Wilcoxon_p", "Wilcoxon_p_Holm"]].to_string(index=False))

# Supplementary tests (cic_supplement.py): re-apply the zero-variance rule of corrected_ttest (a difference that is
# identical and non-zero in every fold gets p = 0, not 1) and recompute Holm within each reference/metric family.
sup = pd.read_csv(base.OUT_DIR / "supp_cic_significance_holm.csv")
fix = (sup["Corrected_t"] == 0) & (sup["Mean_Diff"] != 0)
sup.loc[fix, "Corrected_p"] = 0.0
for _, idx in sup.groupby(["Reference", "Metric"]).groups.items():
    sup.loc[idx, "Corrected_p_Holm"] = holm(sup.loc[idx, "Corrected_p"])
    sup.loc[idx, "Wilcoxon_p_Holm"] = holm(sup.loc[idx, "Wilcoxon_p"])
sup.to_csv(base.OUT_DIR / "supp_cic_significance_holm.csv", index=False)
print(f"\nSupplementary tests: {int(fix.sum())} zero-variance row(s) corrected")
print(sup[sup.Reference == "ID-Lookup"][["Metric", "Other", "Corrected_p", "Corrected_p_Holm", "Wilcoxon_p_Holm"]].round(3).to_string(index=False))
