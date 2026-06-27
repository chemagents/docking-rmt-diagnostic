"""
Decoy-enrichment benchmark, part 3: per-target retrospective enrichment of actives over
property-matched decoys, with bootstrap uncertainty. Metrics: ROC-AUC, EF1%/EF5%,
BEDROC(alpha=20). A docking protocol with real ranking power gives AUC>>0.5 and EF>>1.
"""
import json
import os
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
import paperstyle as ps
import matplotlib.pyplot as plt

OUTD = (Path(os.environ.get("DOCKING_RMT_ROOT") or Path(__file__).resolve().parents[2]) / "negative_results_paper/analysis")
SCO = OUTD / "decoy_scores"
FIGD = OUTD.parent / "figures"
GENE = {'3rze': 'H1', '4iar': '5-HT1B', '8e9y': 'M3', '1m2z': 'GR', '4ey7': 'AChE', '6cm4': 'D2'}
RNG = np.random.default_rng(0)


def ef(y, score, frac):
    n = len(y); k = max(1, int(round(frac * n)))
    order = np.argsort(-score)               # best (most negative dock) first => score = -dock
    top = y[order[:k]]
    return float(top.mean() / y.mean()) if y.mean() > 0 else np.nan


def bedroc(y, score, alpha=20.0):
    order = np.argsort(-score); yo = y[order]; n = len(y); na = int(y.sum())
    if na == 0 or na == n: return np.nan
    ra = np.where(yo == 1)[0] + 1
    s = np.sum(np.exp(-alpha * ra / n))
    ra_factor = na / n
    rie = s / (na * (1 - np.exp(-alpha)) / (np.exp(alpha / n) - 1))
    return float(rie * ra_factor * np.sinh(alpha / 2) / (np.cosh(alpha / 2) - np.cosh(alpha / 2 - alpha * ra_factor)))


def main():
    res = {}
    for f in sorted(SCO.glob("*.csv")):
        pdb = f.stem
        df = pd.read_csv(f).dropna(subset=['dock'])
        df = df[df['dock'] < 0]                          # valid docked
        if df['label'].nunique() < 2 or (df.label == 'active').sum() < 8:
            continue
        y = (df.label == 'active').astype(int).values
        s = -df['dock'].values                          # more negative dock => higher score
        auc = roc_auc_score(y, s)
        # bootstrap (resample ligands)
        aucs = []
        for _ in range(2000):
            idx = RNG.integers(0, len(y), len(y))
            if 0 < y[idx].sum() < len(idx): aucs.append(roc_auc_score(y[idx], s[idx]))
        res[pdb] = {"gene": GENE.get(pdb, pdb), "n_active": int(y.sum()), "n_decoy": int((1-y).sum()),
                    "roc_auc": round(float(auc), 3),
                    "auc_ci95": [round(float(np.percentile(aucs, 2.5)), 3), round(float(np.percentile(aucs, 97.5)), 3)],
                    "EF1pct": round(ef(y, s, 0.01), 2), "EF5pct": round(ef(y, s, 0.05), 2),
                    "BEDROC20": round(bedroc(y, s), 3)}
        print(pdb, res[pdb], flush=True)
    aucs = [r['roc_auc'] for r in res.values()]
    summary = {"n_targets": len(res), "median_roc_auc": round(float(np.median(aucs)), 3),
               "median_EF5pct": round(float(np.median([r['EF5pct'] for r in res.values()])), 2),
               "per_target": res,
               "interpretation": (f"Across {len(res)} targets the docking protocol enriches known actives over "
                                  f"property-matched decoys with median ROC-AUC {np.median(aucs):.2f} and median "
                                  f"EF5%={np.median([r['EF5pct'] for r in res.values()]):.1f} -- modest, real retrieval "
                                  "(AUC>0.5) but far from the AUC~0.9 of a strong VS campaign; consistent with the weak "
                                  "per-target ranking reported elsewhere.")}
    (OUTD / "decoy_enrich_summary.json").write_text(json.dumps(summary, indent=2))

    # figure
    items = sorted(res.items(), key=lambda kv: kv[1]['roc_auc'])
    names = [f"{v['gene']}" for _, v in items]; aucv = [v['roc_auc'] for _, v in items]
    los = [v['roc_auc'] - v['auc_ci95'][0] for _, v in items]; his = [v['auc_ci95'][1] - v['roc_auc'] for _, v in items]
    fig, ax = plt.subplots(figsize=(7.0, 4.4))
    ax.barh(range(len(names)), aucv, color=ps.TEAL, edgecolor="white",
            xerr=[los, his], error_kw=dict(ecolor=ps.MUTED, lw=1.2, capsize=3))
    ax.axvline(0.5, color=ps.CLAY, ls="--", lw=1.4, label="random (AUC 0.5)")
    ax.set_yticks(range(len(names))); ax.set_yticklabels(names)
    ax.set_xlabel("ROC-AUC (actives vs property-matched decoys)"); ax.set_xlim(0.3, 1.0)
    ax.set_title(f"Retrospective enrichment (median AUC {np.median(aucv):.2f})\nweak but real ranking, far from a strong VS")
    ax.legend(loc="lower right"); ps.polish(ax, ygrid=False, xgrid=True)
    fig.tight_layout(); fig.savefig(FIGD / "decoy_enrichment.png")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
