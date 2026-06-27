"""
Symmetric falsifiable negative control on the ACUTE-TOX (LD50) 44-receptor panel,
mirroring the pesticide-residue 12/12 negative control.

Protocol (per Butina-cluster group fold, leak-free):
  1. Fit RMT on TRAIN docking only: corr matrix -> eigh -> signal modes > lambda_plus
     -> reconstruct (denoise) docking by projecting onto the signal subspace.
  2. Train a structure baseline (Morgan FP 2048 + physchem 7) and test whether adding
     raw docking / RMT-denoised docking / row-shuffled docking changes held-out R2.

If RMT-denoised docking adds ~0 over structure (as in the pesticide system), the panel
carries no structure-independent predictive signal -> negative control passes.
"""
import json
import os
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import r2_score
from scipy.stats import spearmanr

ROOT = Path(os.environ.get("DOCKING_RMT_ROOT") or Path(__file__).resolve().parents[2])
DATA = ROOT / "toxicodynamics/data/df_final.csv"
OUTD = ROOT / "negative_results_paper/analysis"

DOCK = ['1m2z','1pbq','1xoq','2rh1','2vt4','2ydo','2z5x','3b66','3kk6','3ln1',
        '3rze','4djh','4ey7','4iar','4mqs','4n6h','5cxv','5i71','5tvn','5u09',
        '5va1','6cm4','6kpf','6kux','6lqa','6pdj','6x3x','6y1z','7f8y','7kwe',
        '7ljd','7wc9','7xnk','7ym8','8e9y','8ef6','8fhs','8pjk','8st0','8wty',
        '8xvk','8yn3','9eo4','V1A']
PHYS = ['MW, g/mol','logP','volume','tpsa','hbd','hba','rotatable_bonds']
NFOLDS = 5
RNG = np.random.default_rng(0)


def rmt_reconstruct(Xtr, Xte):
    """Project docking onto its TRAIN-fit signal subspace (RMT denoise)."""
    mu = Xtr.mean(0); sd = Xtr.std(0, ddof=1); sd[sd < 1e-9] = 1.0
    Ztr = (Xtr - mu) / sd
    C = (Ztr.T @ Ztr) / (len(Xtr) - 1)
    evals, evecs = np.linalg.eigh(C)
    evals = evals[::-1]; evecs = evecs[:, ::-1]
    q = Xtr.shape[1] / Xtr.shape[0]
    lam_plus = (1 + np.sqrt(q)) ** 2
    sig = evals > lam_plus
    V = evecs[:, sig]
    rec_tr = ((Ztr @ V) @ V.T) * sd + mu
    Zte = (Xte - mu) / sd
    rec_te = ((Zte @ V) @ V.T) * sd + mu
    return rec_tr, rec_te, int(sig.sum())


def model():
    return HistGradientBoostingRegressor(max_iter=250, learning_rate=0.06,
                                         max_leaf_nodes=31, l2_regularization=1.0,
                                         random_state=0)


def main():
    df = pd.read_csv(DATA)
    tcol = [c for c in df.columns if c.replace("\n", " ").strip().startswith("-lgLD50")][0]
    y = pd.to_numeric(df[tcol], errors="coerce").values
    groups = df["Butina_clusters"].values

    Xdock = df[DOCK].apply(pd.to_numeric, errors="coerce").clip(upper=0)
    Xdock = Xdock.fillna(Xdock.mean()).values
    Xphys = df[PHYS].apply(pd.to_numeric, errors="coerce").fillna(0).values
    fp_cols = [f"FP_{i}" for i in range(2048)]
    Xfp = df[fp_cols].apply(pd.to_numeric, errors="coerce").fillna(0).values.astype(np.float32)
    Xstruct = np.hstack([Xfp, Xphys])
    print(f"N={len(df)} | struct dim={Xstruct.shape[1]} | dock dim={Xdock.shape[1]}")

    gkf = GroupKFold(n_splits=NFOLDS)
    rows = []
    n_sig_modes = []
    for k, (tr, te) in enumerate(gkf.split(Xstruct, y, groups)):
        rec_tr, rec_te, nsig = rmt_reconstruct(Xdock[tr], Xdock[te])
        n_sig_modes.append(nsig)
        # row-shuffle docking on the TEST set to break molecule<->vector match (neg control)
        perm = RNG.permutation(len(te))
        dock_shuf_te = Xdock[te][perm]

        feats = {
            "struct":            (Xstruct[tr], Xstruct[te]),
            "dock_raw":          (Xdock[tr], Xdock[te]),
            "dock_rmt":          (rec_tr, rec_te),
            "struct+dock_raw":   (np.hstack([Xstruct[tr], Xdock[tr]]),
                                  np.hstack([Xstruct[te], Xdock[te]])),
            "struct+dock_rmt":   (np.hstack([Xstruct[tr], rec_tr]),
                                  np.hstack([Xstruct[te], rec_te])),
            "struct+dock_shuf":  (np.hstack([Xstruct[tr], Xdock[tr]]),
                                  np.hstack([Xstruct[te], dock_shuf_te])),
        }
        fold = {"fold": k, "n_sig_modes": nsig}
        for name, (Xtr, Xte) in feats.items():
            m = model().fit(Xtr, y[tr])
            pred = m.predict(Xte)
            fold[f"R2_{name}"] = r2_score(y[te], pred)
            fold[f"rho_{name}"] = spearmanr(y[te], pred).correlation
        rows.append(fold)
        print(f"fold {k}: nsig={nsig} | "
              f"struct={fold['R2_struct']:.3f} "
              f"+dock_raw={fold['R2_struct+dock_raw']:.3f} "
              f"+dock_rmt={fold['R2_struct+dock_rmt']:.3f} "
              f"+shuf={fold['R2_struct+dock_shuf']:.3f} "
              f"dock_rmt_only={fold['R2_dock_rmt']:.3f}")

    R = pd.DataFrame(rows)
    R.to_csv(OUTD / "rmt_negcontrol_ld50_folds.csv", index=False)

    def ms(col):
        return float(R[col].mean()), float(R[col].std())

    summary = {"n_folds": NFOLDS, "n_signal_modes_per_fold": n_sig_modes}
    for name in ["struct", "dock_raw", "dock_rmt", "struct+dock_raw",
                 "struct+dock_rmt", "struct+dock_shuf"]:
        mu, sd = ms(f"R2_{name}")
        summary[f"R2_{name}"] = {"mean": mu, "std": sd}
    base = R["R2_struct"]
    for name in ["struct+dock_raw", "struct+dock_rmt", "struct+dock_shuf"]:
        d = (R[f"R2_{name}"] - base)
        summary[f"dR2_{name}_over_struct"] = {
            "mean": float(d.mean()), "std": float(d.std()),
            "n_positive_folds": int((d > 0).sum()), "n_folds": NFOLDS}
    (OUTD / "rmt_negcontrol_ld50_summary.json").write_text(json.dumps(summary, indent=2))
    print("\n==== SUMMARY ====")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
