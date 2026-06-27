"""
Contrast test: does adding 3 purpose-chosen hepatic antitargets (BSEP=8pm6,
FXR=6itm, PXR=9fzj) -- a transporter + 2 nuclear receptors, binding sites
maximally unlike the GPCR/ion-channel-dominated original 44 -- add a genuine
new spectral dimension, or do they collapse onto the same general-binding axis?
"""
import json
import os
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("DOCKING_RMT_ROOT") or Path(__file__).resolve().parents[2])
OUTD = ROOT / "negative_results_paper/analysis"
DATA = ROOT / "df_final_v4.csv"

ORIG44 = ['1m2z','1pbq','1xoq','2rh1','2vt4','2ydo','2z5x','3b66','3kk6','3ln1',
          '3rze','4djh','4ey7','4iar','4mqs','4n6h','5cxv','5i71','5tvn','5u09',
          '5va1','6cm4','6kpf','6kux','6lqa','6pdj','6x3x','6y1z','7f8y','7kwe',
          '7ljd','7wc9','7xnk','7ym8','8e9y','8ef6','8fhs','8pjk','8st0','8wty',
          '8xvk','8yn3','9eo4','V1A']
NEW3 = {'8pm6': 'BSEP (transporter)', '6itm': 'FXR (nuclear receptor)',
        '9fzj': 'PXR (nuclear receptor)'}


def rmt(X):
    X = X.clip(upper=0)
    X = X.fillna(X.mean())
    N, P = X.shape
    q = P / N
    lam_plus = (1 + np.sqrt(q)) ** 2
    lam_minus = (1 - np.sqrt(q)) ** 2
    Z = (X - X.mean()) / X.std(ddof=1)
    C = (Z.values.T @ Z.values) / (N - 1)
    evals = np.linalg.eigvalsh(C)[::-1]
    total = evals.sum()
    return {
        "N": int(N), "P": int(P), "q": float(q),
        "lambda_plus": float(lam_plus),
        "n_signal": int((evals > lam_plus).sum()),
        "n_below_minus": int((evals < lam_minus).sum()),
        "signal_var_frac": float(evals[evals > lam_plus].sum() / total),
        "pc1_frac": float(evals[0] / total),
        "pc12_frac": float(evals[:2].sum() / total),
        "pc123_frac": float(evals[:3].sum() / total),
        "eff_rank_PR": float(total**2 / (evals**2).sum()),
        "top5_eig": [float(v) for v in evals[:5]],
    }, Z


def main():
    df = pd.read_csv(DATA)
    Xall = df[ORIG44 + list(NEW3)].apply(pd.to_numeric, errors="coerce")

    r44, _ = rmt(Xall[ORIG44].copy())
    r47, _ = rmt(Xall[ORIG44 + list(NEW3)].copy())

    # correlation of each NEW protein with the mean of the original 44 (general axis)
    Xc = Xall.clip(upper=0).fillna(Xall.clip(upper=0).mean())
    mean44 = Xc[ORIG44].mean(axis=1)
    new_corr = {}
    for p, name in NEW3.items():
        rho = float(np.corrcoef(Xc[p], mean44)[0, 1])
        new_corr[p] = {"name": name, "pearson_with_mean44": rho}

    out = {
        "panel_44_original": r44,
        "panel_47_with_new_hepatic": r47,
        "new_protein_correlation_with_general_axis": new_corr,
        "interpretation": (
            "If the 3 purpose-added hepatic targets carried independent mechanism, "
            "n_signal and effective rank would rise by up to 3 and each would correlate "
            "weakly with the panel mean. Observed below."
        ),
    }
    (OUTD / "rmt_panel_v4_contrast.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
