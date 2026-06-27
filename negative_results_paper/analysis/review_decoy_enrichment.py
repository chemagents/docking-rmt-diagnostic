"""
Reviewer comment (8): redocking validates pose-finding, not affinity ranking. Add a
retrospective, property-matched decoy-enrichment benchmark on a representative subset
of targets. Decoys are MW/logP-matched but topologically dissimilar non-binders drawn
from the dataset (decoy_build.py). For each target we score actives vs decoys by the
docking score (more negative = stronger) and report ROC-AUC and enrichment factors.

This benchmark is small (the targets whose decoy docking completed) and is reported as a
bounded check on ranking power, complementing the geometric redocking validation.
"""
import os, warnings; warnings.filterwarnings('ignore')
import json
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score

OUTD = (Path(os.environ.get("DOCKING_RMT_ROOT") or Path(__file__).resolve().parents[2]) / "negative_results_paper/analysis")
SCD = OUTD / "decoy_scores"
GENE = {"1m2z": "NR3C1 (GR)", "1pbq": "GRIN1 (NMDA)", "1xoq": "PDE4D",
        "2rh1": "ADRB2 (beta2)", "2vt4": "ADRB1 (beta1)", "2ydo": "ADORA2A (A2A)",
        "3b66": "AR (androgen)", "3ln1": "PTGS2 (COX-2)", "4djh": "OPRK1 (kappa-opioid)"}


def enrichment_factor(y, score, frac):
    """EF at the top `frac` ranked by score (higher score = more active-like)."""
    n = len(y); k = max(1, int(round(frac * n)))
    order = np.argsort(-score)
    top = y[order[:k]]
    hit_rate_top = top.mean()
    base_rate = y.mean()
    return float(hit_rate_top / base_rate) if base_rate > 0 else np.nan


def main():
    per = {}
    aucs, ef1, ef5 = [], [], []
    for f in sorted(SCD.glob("*.csv")):
        pdb = f.stem
        d = pd.read_csv(f)
        d = d.dropna(subset=["dock"])
        d = d[np.isfinite(d["dock"])]
        y = (d["label"].values == "active").astype(int)
        if y.sum() < 5 or (1 - y).sum() < 5:
            continue
        # more negative dock = stronger binder -> active-like score = -dock
        s = -d["dock"].values
        auc = roc_auc_score(y, s)
        e1 = enrichment_factor(y, s, 0.01)
        e5 = enrichment_factor(y, s, 0.05)
        per[pdb] = {"gene": GENE.get(pdb, pdb), "n_active": int(y.sum()),
                    "n_decoy": int((1 - y).sum()), "roc_auc": float(auc),
                    "EF1pct": e1, "EF5pct": e5}
        aucs.append(auc); ef1.append(e1); ef5.append(e5)
    out = {"n_targets": len(per), "per_target": per,
           "median_roc_auc": float(np.median(aucs)),
           "mean_roc_auc": float(np.mean(aucs)),
           "auc_range": [float(np.min(aucs)), float(np.max(aucs))],
           "median_EF1pct": float(np.nanmedian(ef1)),
           "median_EF5pct": float(np.nanmedian(ef5)),
           "note": "property-matched (MW+/-25, logP+/-0.6) topologically-dissimilar decoys; "
                   "subset of panel targets whose decoy docking completed."}
    (OUTD / "review_decoy_enrichment_summary.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
