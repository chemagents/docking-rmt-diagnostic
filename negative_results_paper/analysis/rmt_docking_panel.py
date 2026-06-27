"""
RMT (Marchenko-Pastur) spectral analysis of the 44-receptor safety/off-target
DOCKING panel on the acute-toxicity (LD50) dataset.

This transfers the architectural solution from the Activity/pesticide project
(rmt_analysis on 390 residue-term energies) to the acute-toxicity docking panel,
to test spectrally whether the 44-target panel is a single collinear
"general-binding" axis (memory/PCA say docking PC1 ~ 68.5%).

Outputs: JSON summary + a MP-spectrum figure.
"""
import json
import os
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("DOCKING_RMT_ROOT") or Path(__file__).resolve().parents[2])
DATA = ROOT / "toxicodynamics/data/df_final.csv"
OUTD = ROOT / "negative_results_paper/analysis"
FIGD = ROOT / "negative_results_paper/figures"

# 44 docking targets (PDB codes), cols 18-61 in df_final.csv
DOCK = ['1m2z','1pbq','1xoq','2rh1','2vt4','2ydo','2z5x','3b66','3kk6','3ln1',
        '3rze','4djh','4ey7','4iar','4mqs','4n6h','5cxv','5i71','5tvn','5u09',
        '5va1','6cm4','6kpf','6kux','6lqa','6pdj','6x3x','6y1z','7f8y','7kwe',
        '7ljd','7wc9','7xnk','7ym8','8e9y','8ef6','8fhs','8pjk','8st0','8wty',
        '8xvk','8yn3','9eo4','V1A']

TARGET = "-lgLD50\n mol/kg"  # column name (embedded newline) — resolve robustly below

def main():
    df = pd.read_csv(DATA)
    # resolve target column robustly
    tcol = [c for c in df.columns if c.replace("\n"," ").strip().startswith("-lgLD50")][0]
    y = pd.to_numeric(df[tcol], errors="coerce")

    miss = [c for c in DOCK if c not in df.columns]
    assert not miss, f"missing docking cols: {miss}"

    X = df[DOCK].apply(pd.to_numeric, errors="coerce")
    n_nan = int(X.isna().sum().sum())
    # clip pathological positive docking outliers to 0 (memory: max ~274)
    X = X.clip(upper=0)
    # mean-impute the few NaN (6kpf has ~223)
    X = X.fillna(X.mean())

    N, P = X.shape
    q = P / N
    lam_plus = (1 + np.sqrt(q))**2
    lam_minus = (1 - np.sqrt(q))**2

    # correlation matrix
    Z = (X - X.mean()) / X.std(ddof=1)
    C = (Z.T @ Z).values / (N - 1)
    evals, evecs = np.linalg.eigh(C)
    evals = evals[::-1]
    evecs = evecs[:, ::-1]
    total = evals.sum()  # == P for a correlation matrix

    sig_mask = evals > lam_plus
    n_signal = int(sig_mask.sum())
    n_below = int((evals < lam_minus).sum())
    n_bulk = int(((evals >= lam_minus) & (evals <= lam_plus)).sum())
    signal_var_frac = float(evals[sig_mask].sum() / total)

    pc1_frac = float(evals[0] / total)
    pc12 = float(evals[:2].sum() / total)
    pc13 = float(evals[:3].sum() / total)
    pc15 = float(evals[:5].sum() / total)

    # participation ratio of leading eigenvectors
    def PR(v):
        return float((v**2).sum()**2 / (v**4).sum())
    pr_top = [PR(evecs[:, i]) for i in range(5)]

    # effective dimensionality (Shannon entropy of normalized spectrum)
    p = evals / total
    eff_dim = float(np.exp(-(p * np.log(p)).sum()))
    # participation-ratio effective rank of the whole spectrum
    pr_rank = float((evals.sum()**2) / (evals**2).sum())

    # mean absolute off-diagonal correlation
    R = np.corrcoef(Z.values, rowvar=False)
    iu = np.triu_indices(P, k=1)
    mean_abs_offdiag = float(np.abs(R[iu]).mean())
    median_abs_offdiag = float(np.median(np.abs(R[iu])))

    # how the leading mode relates to "average binding" (the general-binding axis)
    pc1_scores = Z.values @ evecs[:, 0]
    mean_dock = Z.values.mean(axis=1)
    # sign-agnostic
    corr_pc1_meandock = float(abs(np.corrcoef(pc1_scores, mean_dock)[0, 1]))

    # correlation of leading PCs with toxicity (sign-agnostic Spearman-free quick view)
    from scipy.stats import spearmanr
    good = y.notna().values
    rho_pc = []
    for i in range(5):
        s = Z.values @ evecs[:, i]
        rho_pc.append(float(spearmanr(s[good], y.values[good]).correlation))

    summary = {
        "dataset": "df_final.csv (acute oral LD50, rat)",
        "N_molecules": int(N),
        "P_docking_targets": int(P),
        "n_nan_in_raw_docking": n_nan,
        "q_aspect_ratio": float(q),
        "lambda_plus": float(lam_plus),
        "lambda_minus": float(lam_minus),
        "n_signal_eigs_above_lambda_plus": n_signal,
        "n_bulk_in_MP_band": n_bulk,
        "n_below_lambda_minus": n_below,
        "signal_variance_fraction": signal_var_frac,
        "top8_eigenvalues": [float(v) for v in evals[:8]],
        "pc1_variance_fraction": pc1_frac,
        "pc1_2_cum": pc12,
        "pc1_3_cum": pc13,
        "pc1_5_cum": pc15,
        "participation_ratio_top5": pr_top,
        "effective_dim_entropy": eff_dim,
        "participation_ratio_effrank_full": pr_rank,
        "mean_abs_offdiag_corr": mean_abs_offdiag,
        "median_abs_offdiag_corr": median_abs_offdiag,
        "abs_corr_PC1_vs_mean_docking": corr_pc1_meandock,
        "spearman_topPCs_vs_neglgLD50": rho_pc,
    }
    (OUTD / "rmt_docking_panel_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))

    # save full spectrum
    pd.DataFrame({
        "rank": np.arange(1, P + 1),
        "eigenvalue": evals,
        "var_fraction": evals / total,
        "cum_var_fraction": np.cumsum(evals) / total,
        "above_lambda_plus": evals > lam_plus,
    }).to_csv(OUTD / "rmt_docking_panel_spectrum.csv", index=False)

    # ---- figure ----
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))

    # left: histogram of eigenvalues vs MP band
    ax1.hist(evals, bins=60, color="#9ab", edgecolor="white", linewidth=0.4)
    ax1.axvspan(lam_minus, lam_plus, color="#d33", alpha=0.18,
                label=f"MP band [{lam_minus:.3f}, {lam_plus:.3f}]")
    ax1.axvline(lam_plus, color="#d33", lw=1.2, ls="--")
    ax1.set_xlabel("eigenvalue $\\lambda$")
    ax1.set_ylabel("count")
    ax1.set_title(f"Eigenvalue spectrum, 44-receptor docking panel\n"
                  f"N={N}, P={P}, q={q:.4f}")
    ax1.annotate(f"{n_signal} signal eigenvalue(s) > $\\lambda_+$\n"
                 f"carry {signal_var_frac*100:.1f}% of variance\n"
                 f"$\\lambda_1$={evals[0]:.1f} (PC1 = {pc1_frac*100:.1f}%)",
                 xy=(0.42, 0.62), xycoords="axes fraction", fontsize=8.5,
                 bbox=dict(boxstyle="round", fc="#fff7e6", ec="#caa"))
    ax1.legend(fontsize=8, loc="upper right")

    # right: scree (log)
    ax2.semilogy(np.arange(1, P + 1), evals, "o-", ms=4, color="#26527a")
    ax2.axhline(lam_plus, color="#d33", lw=1.2, ls="--",
                label=f"$\\lambda_+$={lam_plus:.3f}")
    sig_idx = np.where(sig_mask)[0]
    ax2.semilogy(sig_idx + 1, evals[sig_idx], "o", ms=7, mfc="none",
                 mec="#d33", mew=1.5, label=f"signal ({n_signal})")
    ax2.set_xlabel("eigenvalue rank")
    ax2.set_ylabel("eigenvalue (log)")
    ax2.set_title("Scree plot")
    ax2.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(FIGD / "rmt_docking_panel_spectrum.png", dpi=300)
    fig.savefig(FIGD / "rmt_docking_panel_spectrum.pdf")
    print("\nWROTE figure ->", FIGD / "rmt_docking_panel_spectrum.png")


if __name__ == "__main__":
    main()
