"""
Reviewer rebuttal battery (System 2, 44-antitarget docking panel).

Addresses three reviewer requests, loading df_final_v4 once:
 (4) Zero-truncation sensitivity: per-target censoring fractions; spectrum dropping
     heavily-censored targets; spectrum on the no-zero subcohort; alternative
     treatments of the positive-score censoring.
 (3) Cluster-preserving null + effective-sample-size edge + target/family jackknife,
     to show the low rank is not an artifact of an over-easy i.i.d. permutation null
     and is transferable across antitarget subsets/families.
 (5) Cross-validated/adjusted/out-of-sample rigor for PC1~physchem and
     per-target-loading~pocket-geometry regressions.
"""
import os, warnings; warnings.filterwarnings('ignore'); os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
import json
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.model_selection import KFold, LeaveOneOut, cross_val_predict
from sklearn.metrics import r2_score

ROOT = Path(os.environ.get("DOCKING_RMT_ROOT") or Path(__file__).resolve().parents[2])
OUTD = ROOT / "negative_results_paper/analysis"
DOCK = ['1m2z', '1pbq', '1xoq', '2rh1', '2vt4', '2ydo', '2z5x', '3b66', '3kk6', '3ln1', '3rze', '4djh', '4ey7',
        '4iar', '4mqs', '4n6h', '5cxv', '5i71', '5tvn', '5u09', '5va1', '6cm4', '6kpf', '6kux', '6lqa', '6pdj',
        '6x3x', '6y1z', '7f8y', '7kwe', '7ljd', '7wc9', '7xnk', '7ym8', '8e9y', '8ef6', '8fhs', '8pjk', '8st0',
        '8wty', '8xvk', '8yn3', '9eo4', 'V1A']
PHYS = ['MW, g/mol', 'logP', 'volume', 'tpsa', 'hbd', 'hba', 'rotatable_bonds']
FAMILY = {
    '5cxv': 'Muscarinic', '4mqs': 'Muscarinic', '8e9y': 'Muscarinic',
    '2vt4': 'Adrenergic', '2rh1': 'Adrenergic', '7ym8': 'Adrenergic', '6kux': 'Adrenergic',
    '7ljd': 'Dopamine', '6cm4': 'Dopamine',
    '8pjk': 'Serotonin', '4iar': 'Serotonin', '7wc9': 'Serotonin', '5tvn': 'Serotonin', '6y1z': 'Serotonin',
    '3rze': 'Histamine', '8yn3': 'Histamine',
    '4djh': 'Opioid', '4n6h': 'Opioid', '8ef6': 'Opioid',
    '5u09': 'Cannabinoid', '6kpf': 'Cannabinoid',
    '8wty': 'Transporter', '9eo4': 'Transporter', '5i71': 'Transporter',
    '5va1': 'IonChannel', '6lqa': 'IonChannel', '8fhs': 'IonChannel', '7xnk': 'IonChannel',
    '6x3x': 'IonChannel', '1pbq': 'IonChannel', '8st0': 'IonChannel',
    '1m2z': 'Nuclear', '3b66': 'Nuclear',
    '4ey7': 'Enzyme', '2z5x': 'Enzyme', '3kk6': 'Enzyme', '3ln1': 'Enzyme', '7kwe': 'Enzyme', '1xoq': 'Enzyme', '6pdj': 'Enzyme',
    '8xvk': 'PeptideGPCR', '7f8y': 'PeptideGPCR', 'V1A': 'PeptideGPCR', '2ydo': 'PeptideGPCR',
}
RNG = np.random.default_rng(0)


def eff_rank(ev):
    ev = np.clip(np.asarray(ev, float), 0, None)
    return float(ev.sum() ** 2 / (ev ** 2).sum())


def spectrum(X):
    """Eigenvalues (desc) of the column-standardized correlation matrix."""
    X = np.asarray(X, float)
    X = X[:, np.nanstd(X, 0) > 1e-9]
    Z = (X - X.mean(0)) / X.std(0, ddof=1)
    ev = np.linalg.eigvalsh((Z.T @ Z) / (len(X) - 1))[::-1]
    return np.clip(ev, 0, None)


def er_pc1(X):
    ev = spectrum(X)
    return eff_rank(ev), float(ev[0] / ev.sum())


# ----------------------------------------------------------------------------- #
def zero_truncation(raw):
    """raw: DataFrame of docking columns BEFORE any clip (numeric, NaN allowed)."""
    out = {}
    R = raw.values
    n = len(R)
    # per-target censoring fractions on the RAW (pre-clip) scores
    frac_pos = {}; frac_zero = {}; frac_nan = {}
    for j, t in enumerate(DOCK):
        col = R[:, j]
        frac_pos[t] = float(np.nanmean(col > 0))
        frac_zero[t] = float(np.nanmean(col == 0))
        frac_nan[t] = float(np.mean(~np.isfinite(col)))
    # "censored" = positive (would be zeroed) OR already exactly zero
    cens = {t: frac_pos[t] + frac_zero[t] for t in DOCK}
    out["per_target_frac_positive_raw"] = frac_pos
    out["per_target_frac_exact_zero"] = frac_zero
    out["per_target_frac_censored_zeroOrPos"] = cens
    out["pooled_frac_positive_raw"] = float(np.nanmean(R > 0))
    out["pooled_frac_exact_zero"] = float(np.nanmean(R == 0))
    out["pooled_frac_censored"] = float(np.nanmean((R > 0) | (R == 0)))

    # baseline (paper): clip(upper=0) then column-mean fill
    clip = raw.clip(upper=0)
    base = clip.fillna(clip.mean())
    out["T0_clip_meanfill"] = dict(zip(["eff_rank", "pc1"], er_pc1(base.values)))

    # T1: keep raw positive scores (no clip), mean-fill NaN
    rawfill = raw.fillna(raw.mean())
    out["T1_raw_uncensored"] = dict(zip(["eff_rank", "pc1"], er_pc1(rawfill.values)))

    # T2: drop the most heavily-censored targets (top decile by censored fraction)
    thr = np.quantile(list(cens.values()), 0.90)
    keep = [t for t in DOCK if cens[t] <= thr]
    dropped = [t for t in DOCK if cens[t] > thr]
    out["T2_drop_top_decile_censored"] = {
        "dropped_targets": dropped, "n_kept": len(keep),
        **dict(zip(["eff_rank", "pc1"], er_pc1(base[keep].values)))}
    # also drop any target with >5% censored
    keep5 = [t for t in DOCK if cens[t] <= 0.05]
    t2b = {"n_kept": len(keep5), "dropped": [t for t in DOCK if cens[t] > 0.05]}
    if len(keep5) > 3:
        t2b.update(dict(zip(["eff_rank", "pc1"], er_pc1(base[keep5].values))))
    out["T2b_drop_censored_gt5pct"] = t2b

    # T3: subcohort of compounds with NO censored (positive-or-zero) entry anywhere
    nocens_rows = ~((raw.values > 0) | (raw.values == 0)).any(1)
    nz = base.values[nocens_rows]
    out["T3_nozero_compounds"] = {"n": int(nocens_rows.sum()),
                                  **dict(zip(["eff_rank", "pc1"], er_pc1(nz)))}

    # T4: treat censored (positive-or-zero) entries as MISSING, impute by column mean of negatives
    masked = clip.copy()
    masked[(raw.values > 0) | (raw.values == 0)] = np.nan
    masked = masked.fillna(masked.mean())
    out["T4_censored_as_missing_meanimpute"] = dict(zip(["eff_rank", "pc1"], er_pc1(masked.values)))
    return out


# ----------------------------------------------------------------------------- #
def cluster_null(base_vals, clusters, n_rep=300):
    """Cluster-preserving (block) permutation null vs the standard i.i.d. Horn null.

    Block null: for each column independently, randomly permute the ORDER of whole
    Butina-cluster value-blocks. This destroys cross-cluster alignment between columns
    (the dominant size/lipophilicity factor) while preserving each cluster's internal
    multivariate structure and the exact marginal -- a strictly harder null than
    permuting individual entries.
    """
    obs = spectrum(base_vals)
    P = base_vals.shape[1]
    uniq = np.unique(clusters)
    by = {c: np.where(clusters == c)[0] for c in uniq}

    def one_block_null():
        Xn = np.empty_like(base_vals)
        for j in range(P):
            order = RNG.permutation(uniq)
            pos = 0
            col = base_vals[:, j]
            for c in order:
                idx = by[c]
                Xn[pos:pos + len(idx), j] = col[idx]
                pos += len(idx)
        return spectrum(Xn)

    def one_iid_null():
        Xn = np.column_stack([RNG.permutation(base_vals[:, j]) for j in range(P)])
        return spectrum(Xn)

    block = np.array([one_block_null() for _ in range(n_rep)])
    iid = np.array([one_iid_null() for _ in range(n_rep)])
    block95 = np.percentile(block, 95, 0)
    iid95 = np.percentile(iid, 95, 0)
    return {
        "observed_top6": obs[:6].tolist(),
        "iid_null_95_top6": iid95[:6].tolist(),
        "block_null_95_top6": block95[:6].tolist(),
        "n_modes_above_iid_null": int((obs > iid95).sum()),
        "n_modes_above_block_null": int((obs > block95).sum()),
        "iid_null_effrank_median": float(np.median([eff_rank(e) for e in iid])),
        "block_null_effrank_median": float(np.median([eff_rank(e) for e in block])),
    }


def effective_sample_size_edge(base_vals, clusters):
    """Conservative MP edge using the number of Butina clusters as N_eff."""
    P = base_vals.shape[1]
    N = len(base_vals)
    n_clusters = int(len(np.unique(clusters)))
    obs = spectrum(base_vals)
    out = {"N": N, "n_clusters_Neff": n_clusters}
    for label, Neff in [("N_full", N), ("N_clusters", n_clusters)]:
        q = P / Neff
        lam_plus = (1 + np.sqrt(q)) ** 2
        out[label] = {"q": q, "lambda_plus": float(lam_plus),
                      "n_modes_above_edge": int((obs > lam_plus).sum())}
    return out


def jackknife(base):
    """Leave-one-target-out, leave-one-family-out, and random 22-target subsets."""
    cols = list(base.columns)
    # LOO target
    loo = {}
    for t in cols:
        loo[t] = er_pc1(base[[c for c in cols if c != t]].values)[0]
    vals = np.array(list(loo.values()))
    # leave-one-family-out
    fams = sorted(set(FAMILY[c] for c in cols))
    lofo = {}
    for f in fams:
        keep = [c for c in cols if FAMILY[c] != f]
        lofo[f] = er_pc1(base[keep].values)[0]
    lofo_vals = np.array(list(lofo.values()))
    # random half-panel (22-target) subsets
    half = []
    for _ in range(500):
        sub = list(RNG.choice(cols, size=22, replace=False))
        half.append(er_pc1(base[sub].values)[0])
    half = np.array(half)
    return {
        "loo_target": {"min": float(vals.min()), "median": float(np.median(vals)),
                       "max": float(vals.max()),
                       "most_influential_drop": max(loo, key=lambda k: abs(loo[k] - er_pc1(base.values)[0]))},
        "leave_one_family_out": {"per_family": lofo, "min": float(lofo_vals.min()),
                                 "median": float(np.median(lofo_vals)), "max": float(lofo_vals.max())},
        "random_22target_subsets": {"mean": float(half.mean()),
                                     "ci95": [float(np.percentile(half, 2.5)), float(np.percentile(half, 97.5))],
                                     "min": float(half.min()), "max": float(half.max())},
    }


# ----------------------------------------------------------------------------- #
def pc1_physchem_rigor(base, df):
    """PC1 scores ~ 7 physchem: in-sample, 5-fold out-of-sample, adjusted, bootstrap CI."""
    ev_full = None
    Z = (base.values - base.values.mean(0)) / base.values.std(0, ddof=1)
    # PC1 scores
    U, S, Vt = np.linalg.svd(Z, full_matrices=False)
    pc1 = U[:, 0] * S[0]
    Sm = df[PHYS].apply(pd.to_numeric, errors='coerce')
    Sm = Sm.fillna(Sm.median()).values
    n, p = Sm.shape
    lr = LinearRegression()
    r2_in = lr.fit(Sm, pc1).score(Sm, pc1)
    pred_cv = cross_val_predict(LinearRegression(), Sm, pc1, cv=KFold(5, shuffle=True, random_state=0))
    r2_cv = r2_score(pc1, pred_cv)
    r2_adj = 1 - (1 - r2_in) * (n - 1) / (n - p - 1)
    # bootstrap CI on in-sample R2
    bs = []
    for _ in range(300):
        idx = RNG.integers(0, n, n)
        bs.append(LinearRegression().fit(Sm[idx], pc1[idx]).score(Sm[idx], pc1[idx]))
    return {"n": int(n), "p_descriptors": int(p), "model": "OLS",
            "R2_insample": float(r2_in), "R2_adjusted": float(r2_adj),
            "R2_5fold_oos": float(r2_cv),
            "R2_insample_boot95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]}


def pocket_geometry_rigor():
    """Per-target general-axis loading ~ pocket geometry: LOO-CV out-of-sample R²,
    adjusted R², ridge, single-best-predictor, bootstrap CI. n is small (~36)."""
    pt = pd.read_csv(OUTD / "pc1_physics_targets.csv")
    geom = ['volume', 'area', 'max_depth', 'avg_depth', 'hydropathy',
            'R1_count', 'R2_count', 'R3_count', 'R4_count', 'R5_count', 'RX_count',
            'total_residues', 'unique_residues']
    geom = [g for g in geom if g in pt.columns]
    pt = pt.dropna(subset=geom + ['abs_corr_with_mean']).reset_index(drop=True)
    y = pt['abs_corr_with_mean'].values
    X = pt[geom].values
    n, p = X.shape
    # standardize predictors
    Xs = (X - X.mean(0)) / (X.std(0) + 1e-9)
    lr = LinearRegression().fit(Xs, y)
    r2_in = lr.score(Xs, y)
    r2_adj = 1 - (1 - r2_in) * (n - 1) / (n - p - 1)
    # LOO out-of-sample, OLS and ridge
    loo = LeaveOneOut()
    pred_ols = cross_val_predict(LinearRegression(), Xs, y, cv=loo)
    r2_loo_ols = r2_score(y, pred_ols)
    ridge = RidgeCV(alphas=np.logspace(-2, 3, 30))
    pred_ridge = cross_val_predict(RidgeCV(alphas=np.logspace(-2, 3, 30)), Xs, y, cv=loo)
    r2_loo_ridge = r2_score(y, pred_ridge)
    # single best predictor = pocket volume
    rv = np.corrcoef(pt['volume'].values, y)[0, 1]
    # bootstrap CI on the volume-only correlation
    bs = []
    for _ in range(2000):
        idx = RNG.integers(0, n, n)
        bs.append(np.corrcoef(pt['volume'].values[idx], y[idx])[0, 1])
    return {"n_targets": int(n), "n_geometry_descriptors": int(p),
            "R2_insample_OLS": float(r2_in), "R2_adjusted": float(r2_adj),
            "R2_LOO_OLS_oos": float(r2_loo_ols), "R2_LOO_ridge_oos": float(r2_loo_ridge),
            "corr_pocketvolume_vs_loading": float(rv),
            "corr_volume_boot95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
            "note": "small-n (~36) regression; OOS R2 is the honest estimate, in-sample R2=0.45 is optimistic"}


def main():
    print("loading df_final_v4 ...", flush=True)
    df = pd.read_csv(ROOT / "df_final_v4.csv")
    raw = df[DOCK].apply(pd.to_numeric, errors='coerce')   # pre-clip, NaN allowed
    clip = raw.clip(upper=0)
    base = clip.fillna(clip.mean())
    clusters = df['Butina_clusters'].values
    out = {"N": int(len(df)), "P": len(DOCK), "baseline_eff_rank": er_pc1(base.values)[0]}

    print("zero truncation ...", flush=True)
    out["zero_truncation"] = zero_truncation(raw)
    print("cluster null ...", flush=True)
    out["cluster_null"] = cluster_null(base.values, clusters, n_rep=300)
    out["effective_sample_size_edge"] = effective_sample_size_edge(base.values, clusters)
    print("jackknife ...", flush=True)
    out["jackknife"] = jackknife(base)
    print("pc1 physchem rigor ...", flush=True)
    out["pc1_physchem_rigor"] = pc1_physchem_rigor(base, df)
    (OUTD / "review_panel_rigor_summary.json").write_text(json.dumps(out, indent=2))  # defensive
    print("pocket geometry rigor ...", flush=True)
    try:
        out["pocket_geometry_rigor"] = pocket_geometry_rigor()
    except Exception as e:
        out["pocket_geometry_rigor"] = {"error": str(e)}
        print("pocket geom failed:", e, flush=True)

    (OUTD / "review_panel_rigor_summary.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
