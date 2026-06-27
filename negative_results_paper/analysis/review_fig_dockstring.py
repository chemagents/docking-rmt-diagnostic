"""Figure: DOCKSTRING external validation -- a second, more target-diverse fixed-receptor
Vina panel collapses to the same ~2 effective dimensions as the toxicology panel."""
import json
import os
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import paperstyle as ps; import matplotlib.pyplot as plt

ROOT = Path(os.environ.get("DOCKING_RMT_ROOT") or Path(__file__).resolve().parents[2])
OUTD = ROOT / "negative_results_paper/analysis"
D = json.load(open(OUTD / "review_dockstring_rmt_summary.json"))["complete_data"]
lam = np.array(D["top8_eigenvalues"]); lam_plus = D["lambda_plus"]

fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4.3))

# left: leading eigenvalues vs MP edge
idx = np.arange(1, len(lam) + 1)
b = a1.bar(idx, lam, color=ps.CLAY, width=0.62, edgecolor="white", lw=0.7)
ps.soft_bars(b)
a1.axhline(lam_plus, color=ps.SLATE, ls="--", lw=1.4)
a1.text(len(lam) - 0.2, lam_plus + 0.8, f"MP edge $\\lambda_+$={lam_plus:.2f}", ha="right",
        va="bottom", fontsize=9.5, color=ps.SLATE)
a1.set_yscale("log"); a1.set_xlabel("eigenvalue rank"); a1.set_ylabel("eigenvalue $\\lambda$")
a1.set_xticks(idx)
ps.polish(a1, title="DOCKSTRING: one dominant mode", subtitle="58 targets, 260k molecules; 3 modes above null")
a1.text(0.97, 0.78, f"PC1 = {100*D['pc1_frac']:.0f}%\n($r$=0.995 with mean score)",
        transform=a1.transAxes, ha="right", va="top", fontsize=9.5, color=ps.INK)

# right: effective rank vs nominal target count -- both real panels sit far below y=x
panels = [("Toxicology\npanel", 44, 1.83), ("DOCKSTRING", 58, D["effective_rank"])]
xs = [p[1] for p in panels]; ys = [p[2] for p in panels]
a2.plot([0, 62], [0, 62], color=ps.MUTED, ls=":", lw=1.2)
a2.text(57, 59, "no redundancy\n(eff dim = $P$)", ha="right", va="top", fontsize=9, color=ps.MUTED)
a2.scatter(xs, ys, s=140, color=[ps.TEAL, ps.CLAY], zorder=5, edgecolor="white", lw=1.2)
for (name, x, y), c in zip(panels, [ps.TEAL, ps.CLAY]):
    a2.annotate(f"{name}\neff dim {y:.2f}", (x, y), textcoords="offset points", xytext=(8, 10),
                fontsize=10, color=c, fontweight="bold")
a2.set_xlim(0, 62); a2.set_ylim(0, 62)
a2.set_xlabel("nominal target count $P$"); a2.set_ylabel("participation-ratio effective dimension")
ps.polish(a2, title="Two independent Vina panels collapse alike",
          subtitle="effective dimension $\\approx$ 2 regardless of $P$ or chemistry")

fig.tight_layout()
out = ROOT / "negative_results_paper/figures/dockstring_validation.png"
fig.savefig(out, dpi=300); print("WROTE", out)
