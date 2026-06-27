"""
Reviewers #2, #3, #5 on the rank-two result.

#2 size/logP control made strict: cross-fitted NONLINEAR (gradient-boosting) removal of
   7 physico-chemical descriptors from each docking column, ligand-efficiency
   normalisation, and within-narrow-size-band effective rank.
#3 chemistry-aware uncertainty: bootstrap effective rank by resampling BUTINA CLUSTERS
   (not molecules) -> realistic CI for the eff-rank.
#5 metric robustness: participation-ratio rank, entropy rank, normalised r_eff/P,
   Spearman-correlation rank, and a profile-likelihood intrinsic dimension.
"""
import os, warnings; warnings.filterwarnings('ignore'); os.environ['KMP_DUPLICATE_LIB_OK']='TRUE'
import json
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import KFold
from scipy import stats
from rdkit import Chem
from rdkit import RDLogger; RDLogger.DisableLog('rdApp.*')

ROOT = Path(os.environ.get("DOCKING_RMT_ROOT") or Path(__file__).resolve().parents[2])
OUTD = ROOT / "negative_results_paper/analysis"
DOCK = ['1m2z','1pbq','1xoq','2rh1','2vt4','2ydo','2z5x','3b66','3kk6','3ln1','3rze','4djh','4ey7',
        '4iar','4mqs','4n6h','5cxv','5i71','5tvn','5u09','5va1','6cm4','6kpf','6kux','6lqa','6pdj',
        '6x3x','6y1z','7f8y','7kwe','7ljd','7wc9','7xnk','7ym8','8e9y','8ef6','8fhs','8pjk','8st0',
        '8wty','8xvk','8yn3','9eo4','V1A']
PHYS = ['MW, g/mol', 'logP', 'volume', 'tpsa', 'hbd', 'hba', 'rotatable_bonds']
RNG = np.random.default_rng(0)


def eff_rank(ev):
    ev = np.clip(ev, 0, None); return float(ev.sum()**2 / (ev**2).sum())


def spectrum(X, method='pearson'):
    X = X[:, np.nanstd(X, 0) > 1e-9]
    if method == 'spearman':
        X = np.apply_along_axis(lambda c: stats.rankdata(c), 0, X)
    Z = (X - X.mean(0)) / X.std(0, ddof=1)
    return np.clip(np.linalg.eigvalsh((Z.T @ Z) / (len(X) - 1))[::-1], 0, None)


def entropy_rank(ev):
    p = ev / ev.sum(); p = p[p > 0]; return float(np.exp(-(p * np.log(p)).sum()))


def profile_likelihood_dim(ev):
    """Zhu-Ghodsi profile-likelihood elbow on the eigenvalue scree."""
    n = len(ev); best, bestll = 1, -np.inf
    for q in range(1, n):
        a, b = ev[:q], ev[q:]
        mu1, mu2 = a.mean(), b.mean()
        s2 = ((a - mu1)**2).sum() + ((b - mu2)**2).sum()
        s2 = s2 / (n - 2) if n > 2 else 1e-9
        if s2 <= 0: continue
        ll = stats.norm.logpdf(a, mu1, np.sqrt(s2)).sum() + stats.norm.logpdf(b, mu2, np.sqrt(s2)).sum()
        if ll > bestll: bestll, best = ll, q
    return int(best)


def main():
    df = pd.read_csv(ROOT / "df_final_v4.csv")
    X = df[DOCK].apply(pd.to_numeric, errors='coerce').clip(upper=0); X = X.fillna(X.mean())
    Xv = X.values
    P = len(DOCK)
    out = {"P": P}

    # ---- #5 metric robustness ----
    ev = spectrum(Xv, 'pearson')
    out["pearson"] = {"eff_rank": eff_rank(ev), "pc1_frac": float(ev[0] / ev.sum()),
                      "eff_rank_per_P": eff_rank(ev) / P, "entropy_rank": entropy_rank(ev),
                      "profile_likelihood_dim": profile_likelihood_dim(ev)}
    evs = spectrum(Xv, 'spearman')
    out["spearman"] = {"eff_rank": eff_rank(evs), "pc1_frac": float(evs[0] / evs.sum()),
                       "entropy_rank": entropy_rank(evs)}

    # ---- #3 cluster bootstrap (resample Butina clusters) ----
    cl = df['Butina_clusters'].values
    uniq = np.unique(cl); by = {c: np.where(cl == c)[0] for c in uniq}
    ers = []
    for b in range(500):
        pick = RNG.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([by[c] for c in pick])
        ers.append(eff_rank(spectrum(Xv[idx], 'pearson')))
    out["cluster_bootstrap_eff_rank"] = {"median": float(np.median(ers)),
                                         "ci95": [float(np.percentile(ers, 2.5)), float(np.percentile(ers, 97.5))],
                                         "naive_molecule_ci_was": [1.81, 1.86]}

    # ---- #2 nonlinear size/logP removal (cross-fitted GBM) ----
    S = df[PHYS].apply(pd.to_numeric, errors='coerce').fillna(df[PHYS].apply(pd.to_numeric, errors='coerce').median()).values
    resid = np.zeros_like(Xv)
    kf = KFold(5, shuffle=True, random_state=0)
    for j in range(P):
        pred = np.zeros(len(Xv))
        for tr, te in kf.split(Xv):
            gbm = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, max_depth=4).fit(S[tr], Xv[tr, j])
            pred[te] = gbm.predict(S[te])
        resid[:, j] = Xv[:, j] - pred
    out["nonlinear_size_removed"] = {"eff_rank": eff_rank(spectrum(resid, 'pearson')),
                                     "pc1_frac": float(spectrum(resid, 'pearson')[0] / spectrum(resid, 'pearson').sum()),
                                     "note": "GBM cross-fitted removal of 7 physchem descriptors; vs linear (2.54)"}

    # ligand efficiency (per heavy atom)
    ha = []
    for smi in df['Cleaned SMILES']:
        mm = Chem.MolFromSmiles(str(smi)); ha.append(mm.GetNumHeavyAtoms() if mm else np.nan)
    ha = np.array(ha, float); ha[~np.isfinite(ha)] = np.nanmedian(ha)
    LE = Xv / ha[:, None]
    out["ligand_efficiency"] = {"eff_rank": eff_rank(spectrum(LE, 'pearson')),
                                "pc1_frac": float(spectrum(LE, 'pearson')[0] / spectrum(LE, 'pearson').sum())}

    # within narrow size band (heavy atoms 20-28, ~interquartile)
    lo, hi = np.percentile(ha, 35), np.percentile(ha, 65)
    band = (ha >= lo) & (ha <= hi)
    out["within_size_band"] = {"n": int(band.sum()), "ha_range": [float(lo), float(hi)],
                               "eff_rank": eff_rank(spectrum(Xv[band], 'pearson')),
                               "pc1_frac": float(spectrum(Xv[band], 'pearson')[0] / spectrum(Xv[band], 'pearson').sum())}

    (OUTD / "rank_robustness_summary.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
