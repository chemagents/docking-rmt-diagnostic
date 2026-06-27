"""
Reviewer round 2, comment (1): external validation of the low-rank result on a SECOND,
independent multi-target docking panel. We apply the identical RMT diagnostic to the
open DOCKSTRING dataset (Garcia-Ortegon et al., J. Chem. Inf. Model. 2022): 260,155
molecules x 58 protein targets of AutoDock Vina docking scores, spanning kinases,
GPCRs, nuclear receptors, proteases, etc. -- far more target-diverse than the aminergic-
heavy toxicology panel. If the effective dimension is again far below the target count,
the collapse is a general property of fixed-receptor Vina profiles, not a peculiarity of
the acute-toxicity set.
"""
import os, warnings; warnings.filterwarnings('ignore'); os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
import json
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(os.environ.get("DOCKING_RMT_ROOT") or Path(__file__).resolve().parents[2])
OUTD = ROOT / "negative_results_paper/analysis"
TSV = ROOT / "dockstring-dataset.tsv"
RNG = np.random.default_rng(0)


def eff_rank(ev):
    ev = np.clip(np.asarray(ev, float), 0, None)
    return float(ev.sum() ** 2 / (ev ** 2).sum())


def spectrum(X):
    X = np.asarray(X, float)
    X = X[:, np.nanstd(X, 0) > 1e-9]
    Z = (X - X.mean(0)) / X.std(0, ddof=1)
    ev = np.linalg.eigvalsh((Z.T @ Z) / (len(X) - 1))[::-1]
    return np.clip(ev, 0, None)


def entropy_rank(ev):
    p = ev / ev.sum(); p = p[p > 0]
    return float(np.exp(-(p * np.log(p)).sum()))


def main():
    df = pd.read_csv(TSV, sep='\t')
    targets = [c for c in df.columns if c not in ('inchikey', 'smiles')]
    P = len(targets)
    X = df[targets].apply(pd.to_numeric, errors='coerce')
    # DOCKSTRING convention: scores are min Vina affinities (kcal/mol); clip positives to 0
    # exactly as in the toxicology analysis, for a like-for-like comparison.
    Xc = X.clip(upper=0)
    frac_nan = float(X.isna().mean().mean())
    frac_pos = float((X.values > 0).mean())

    # complete-data spectrum (rows with all targets docked)
    complete = Xc.dropna(axis=0)
    Xcomp = complete.values
    ev_c = spectrum(Xcomp)
    N_c = len(Xcomp)
    q = P / N_c
    lam_plus = (1 + np.sqrt(q)) ** 2
    n_sig = int((ev_c > lam_plus).sum())
    pc1 = float(ev_c[0] / ev_c.sum())
    er = eff_rank(ev_c)

    # general-binding axis signature: PC1 scores vs mean docking score
    Zc = (Xcomp - Xcomp.mean(0)) / Xcomp.std(0, ddof=1)
    U, S, Vt = np.linalg.svd(Zc, full_matrices=False)
    pc1_scores = U[:, 0] * S[0]
    mean_dock = Xcomp.mean(1)
    r_pc1_mean = float(abs(np.corrcoef(pc1_scores, mean_dock)[0, 1]))

    # mean |inter-target correlation|
    C = np.corrcoef(Zc, rowvar=False)
    iu = np.triu_indices(P, 1)
    mean_abs_corr = float(np.mean(np.abs(C[iu])))
    median_abs_corr = float(np.median(np.abs(C[iu])))

    # parallel-analysis (column-permutation) null: 95th pct per rank
    def perm_spectrum():
        Xn = np.column_stack([RNG.permutation(Xcomp[:, j]) for j in range(P)])
        return spectrum(Xn)
    # subsample for the null (speed): 12000 rows preserves marginals well
    sub = Xcomp[RNG.choice(N_c, min(12000, N_c), replace=False)]

    def perm_spectrum_sub():
        Xn = np.column_stack([RNG.permutation(sub[:, j]) for j in range(P)])
        return spectrum(Xn)
    nulls = np.array([perm_spectrum_sub() for _ in range(40)])
    null95 = np.percentile(nulls, 95, 0)
    ev_sub = spectrum(sub)
    n_above_null = int((ev_sub > null95).sum())

    # bootstrap eff-rank (resample molecules)
    ers = []
    for _ in range(80):
        idx = RNG.integers(0, N_c, min(N_c, 15000))
        ers.append(eff_rank(spectrum(Xcomp[idx])))
    er_ci = [float(np.percentile(ers, 2.5)), float(np.percentile(ers, 97.5))]

    # mean-imputed full-matrix spectrum (for completeness)
    Xfull = Xc.fillna(Xc.mean()).values
    ev_full = spectrum(Xfull)

    out = {
        "dataset": "DOCKSTRING (Garcia-Ortegon 2022), AutoDock Vina",
        "N_molecules_total": int(len(df)), "P_targets": P,
        "frac_nan": frac_nan, "frac_positive_scores": frac_pos,
        "complete_data": {
            "N": N_c, "q": q, "lambda_plus": float(lam_plus),
            "n_signal_modes_above_MP": n_sig,
            "n_modes_above_permutation_null": n_above_null,
            "pc1_frac": pc1, "effective_rank": er,
            "effective_rank_boot95": er_ci,
            "entropy_rank": entropy_rank(ev_c),
            "top8_eigenvalues": ev_c[:8].tolist(),
            "abs_corr_PC1_vs_mean_dock": r_pc1_mean,
            "mean_abs_intertarget_corr": mean_abs_corr,
            "median_abs_intertarget_corr": median_abs_corr,
        },
        "full_meanimputed": {"N": int(len(Xfull)), "effective_rank": eff_rank(ev_full),
                             "pc1_frac": float(ev_full[0] / ev_full.sum())},
        "targets": targets,
    }
    (OUTD / "review_dockstring_rmt_summary.json").write_text(json.dumps(out, indent=2))
    print(json.dumps({k: v for k, v in out.items() if k != "targets"}, indent=2))


if __name__ == "__main__":
    main()
