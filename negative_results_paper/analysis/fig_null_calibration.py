"""
#2 figure: calibration of the cluster-preserving block null vs the i.i.d. Horn null.
Panel A: lambda1-test false-positive rate (no genuine factor) under no clustering (sanity),
real-panel clustering, and dense clustering -- the i.i.d. null is anti-conservative; the test
is calibrated with no clustering. Panel B: declared modes vs true latent factor count k
(block null recovers k under realistic low-rank structure).
"""
import json, warnings; warnings.filterwarnings('ignore')
import os
from pathlib import Path
import numpy as np
import paperstyle as ps
import matplotlib.pyplot as plt

OUTD = (Path(os.environ.get("DOCKING_RMT_ROOT") or Path(__file__).resolve().parents[2]) / "negative_results_paper/analysis")
FIGD = OUTD.parent / "figures"
d = json.load(open(OUTD / "null_calibration_clustered_summary.json"))
C = d["conditions"]


def get(regime, k):
    for c in C:
        if c["regime"] == regime and c["k_factor"] == k:
            return c
    return None


fig, ax = plt.subplots(1, 2, figsize=(9.4, 4.2))

# Panel A: lambda1-test FPR (H0, no genuine factor), 3 nulls x 3 regimes
regimes = [("singleton", "no clustering\n(sanity)"), ("real", "real-panel\nclustering"), ("dense", "dense\nclustering")]
labels = [lab for _, lab in regimes]
iid = [get(r, 0)["lambda1_FPR_iid"] for r, _ in regimes]
blk = [get(r, 0)["lambda1_FPR_block"] for r, _ in regimes]
edge = [get(r, 0)["lambda1_FPR_effN_edge"] for r, _ in regimes]
x = np.arange(len(regimes)); w = 0.26
ax[0].bar(x - w, iid, w, color=ps.CLAY, label="i.i.d. Horn null", edgecolor="white")
ax[0].bar(x, blk, w, color=ps.TEAL, label="cluster-block null", edgecolor="white")
ax[0].bar(x + w, edge, w, color=ps.SAGE, label="eff-$N$ MP edge", edgecolor="white")
ax[0].axhline(0.05, color=ps.MUTED, ls=":", lw=1.3, label=r"$\alpha=0.05$")
ax[0].set_xticks(x); ax[0].set_xticklabels(labels, fontsize=9.5)
ax[0].set_ylabel(r"false-positive rate ($\lambda_1$ test)"); ax[0].set_ylim(0, 1.05)
ps.polish(ax[0], title="A  Type-I error under clustering",
          subtitle="no genuine cross-target factor; i.i.d. null is anti-conservative")
ax[0].legend(fontsize=8, loc="upper left")

# Panel B: declared modes vs true k (block null) -- recovery of true low-rank structure
ks = [0, 1, 3]
true_k = ks
# block-declared modes: k=0 pure nuisance (real), k=1 (real), k=3 (dense)
mb = [get("real", 0)["mean_modes_block"], get("real", 1)["mean_modes_block"], get("dense", 3)["mean_modes_block"]]
mi = [get("real", 0)["mean_modes_iid"], get("real", 1)["mean_modes_iid"], get("dense", 3)["mean_modes_iid"]]
ax[1].plot(true_k, true_k, ls="--", lw=1.4, color=ps.MUTED, label="identity (true $k$)")
ax[1].plot(true_k, mb, "o-", ms=6, color=ps.TEAL, label="cluster-block null")
ax[1].plot(true_k, mi, "s-", ms=5, color=ps.CLAY, label="i.i.d. Horn null")
ax[1].set_xlabel("true latent factor count $k$"); ax[1].set_ylabel("declared modes")
ax[1].set_xticks(ks)
ps.polish(ax[1], title="B  Recovery of genuine low-rank structure",
          subtitle="block null tracks true $k$ (1$\\to$1.6, 3$\\to$3.0); i.i.d. over-counts")
ax[1].legend(fontsize=8, loc="upper left")

fig.tight_layout(); fig.savefig(FIGD / "null_calibration.png")
print("WROTE", FIGD / "null_calibration.png")
