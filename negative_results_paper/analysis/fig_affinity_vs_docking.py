"""Figure (revised, reviewer #3): docking collapses harder than real binding -- with
calibrated, imputation-robust numbers and the complete-data same-compound control."""
import json
import os
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import paperstyle as ps; import matplotlib.pyplot as plt

ROOT = Path(os.environ.get("DOCKING_RMT_ROOT") or Path(__file__).resolve().parents[2])
H = json.load(open(ROOT / "negative_results_paper/analysis/honest_comparison_summary.json"))
M = json.load(open(ROOT / "negative_results_paper/analysis/review_matched_exp_docking_summary.json"))
# MATCHED comparison: docking and experiment on the SAME 22 targets, identical preprocessing
dock_matched = M["docking_matched22_fullN"]["eff_rank"]                 # ~1.78
exp_knn = M["experimental_effrank"]["knn5_impute"]["eff_rank"]          # robust dense ~5.7
exp_pairwise = M["experimental_effrank"]["pairwise_complete"]["eff_rank"]  # ~4.5
exp_floor = M["experimental_effrank"]["floor_impute_4"]["eff_rank"]     # inflated ~10
sc_dock = H["docking"]["eff_rank"]; sc_exp = H["experimental"]["eff_rank"]

fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4.4))
# left: SAME 22 targets, matched N and identical missingness/imputation treatment
b1 = a1.bar([0, 1], [dock_matched, exp_knn], color=[ps.CLAY, ps.TEAL], width=0.6, edgecolor="white", lw=0.6)
ps.soft_bars(b1)
a1.errorbar([1], [exp_knn], yerr=[[exp_knn - exp_pairwise], [exp_floor - exp_knn]], fmt='none',
            ecolor=ps.MUTED, capsize=5)
a1.set_xticks([0, 1]); a1.set_xticklabels(["docking\n(same 22 targets)", "experimental\n(22 targets, KNN-robust)"], fontsize=9)
a1.set_ylabel("participation-ratio effective rank"); a1.set_ylim(0, 11)
for x, v in zip([0, 1], [dock_matched, exp_knn]):
    a1.text(x, v + 0.25, f"{v:.2f}", ha="center", fontweight="bold", fontsize=12, color=ps.INK)
a1.text(1, exp_floor + 0.2, "imputation range\n(pairwise 4.5 -- floor 10.3)", ha="center", fontsize=7, color=ps.MUTED)
ps.polish(a1, title="Matched 22-target panel",
          subtitle="same targets & preprocessing; docking stays ~2")

# right: SAME molecules, complete data, 6 co-measured targets (gold standard)
b2 = a2.bar([0, 1], [sc_dock, sc_exp], color=[ps.CLAY, ps.TEAL], width=0.6, edgecolor="white", lw=0.6)
ps.soft_bars(b2)
a2.set_xticks([0, 1]); a2.set_xticklabels(["docking", "experimental"], fontsize=10)
a2.set_ylabel("effective rank (max 6)"); a2.set_ylim(0, 6)
for x, v in zip([0, 1], [sc_dock, sc_exp]):
    a2.text(x, v + 0.12, f"{v:.2f}", ha="center", fontweight="bold", fontsize=12, color=ps.INK)
ps.polish(a2, title="Same 74 molecules",
          subtitle="complete data, 6 co-measured targets")
fig.tight_layout()
out = ROOT / "negative_results_paper/figures/affinity_vs_docking.png"
fig.savefig(out, dpi=300); print("WROTE", out)
print(f"matched22 dock {dock_matched:.2f} | exp KNN {exp_knn:.1f} (pairwise {exp_pairwise:.1f}, floor {exp_floor:.1f}) | "
      f"same-compound dock {sc_dock:.2f} exp {sc_exp:.2f}")
