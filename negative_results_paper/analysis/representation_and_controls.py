"""
Points 1+3+4: representation panel on IDENTICAL folds (5x5 Butina) + positive control.
- ChemBERTa (frozen emb) and FP+physchem baselines, struct vs struct+dock47, with CIs + TOST.
- POSITIVE CONTROL (reviewer #3): the SAME pipeline detects a real increment when one
  exists -- adding a real ADMET block (independent info) gives DeltaR2 > 0, whereas a
  same-size docking block gives ~0. Rules out pipeline insensitivity as the cause of the null.
"""
import os, warnings; warnings.filterwarnings('ignore'); os.environ['KMP_DUPLICATE_LIB_OK']='TRUE'
import json
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import r2_score
from scipy import stats
from catboost import CatBoostRegressor

ROOT = Path(os.environ.get("DOCKING_RMT_ROOT") or Path(__file__).resolve().parents[2])
OUTD = ROOT / "negative_results_paper/analysis"
PROT = ['1m2z','1pbq','1xoq','2rh1','2vt4','2ydo','2z5x','3b66','3kk6','3ln1','3rze','4djh','4ey7',
        '4iar','4mqs','4n6h','5cxv','5i71','5tvn','5u09','5va1','6cm4','6kpf','6kux','6lqa','6pdj',
        '6x3x','6y1z','7f8y','7kwe','7ljd','7wc9','7xnk','7ym8','8e9y','8ef6','8fhs','8pjk','8st0',
        '8wty','8xvk','8yn3','9eo4','V1A']
PHYS = ['MW, g/mol','logP','tpsa','hbd','hba','rotatable_bonds','volume']
ADMET = ['logS','logD','caco2','MDCK','PAMPA','hia','f20','f30','BBB','PPB','logVDss','Fu',
         'cl-plasma','t0.5','pgp_inh','pgp_sub']
N_REPEATS, N_FOLDS, MARGIN = 5, 5, 0.02


def grouped_folds(groups, n_folds, seed):
    rng = np.random.default_rng(seed); uniq = np.unique(groups); rng.shuffle(uniq)
    fold_of = {g: i % n_folds for i, g in enumerate(uniq)}
    fid = np.array([fold_of[g] for g in groups])
    return [(np.where(fid != f)[0], np.where(fid == f)[0]) for f in range(n_folds)]


def cb():
    return CatBoostRegressor(depth=6, iterations=400, learning_rate=0.05, l2_leaf_reg=3.0,
                             verbose=0, random_seed=0, thread_count=4)


def tost(d, margin, test_frac=None):
    """TOST equivalence on mean(d). If test_frac is given, use the Nadeau-Bengio
    corrected-resampled-t variance se^2 = (1/n + rho/(1-rho)) * var, rho=test_frac,
    to account for dependence between overlapping repeated-CV folds (reviewer #2);
    otherwise naive se=sd/sqrt(n). Matches model_landscape_rigor.tost()."""
    d = np.asarray(d); n = len(d); m = d.mean(); var = d.var(ddof=1)
    se = np.sqrt(var / n) if test_frac is None else np.sqrt((1.0/n + test_frac/(1.0-test_frac)) * var)
    p = max(stats.t.sf((m+margin)/se, n-1), stats.t.cdf((m-margin)/se, n-1))
    ci90 = [float(m - stats.t.ppf(0.95, n-1)*se), float(m + stats.t.ppf(0.95, n-1)*se)]
    return {"mean": float(m), "se": float(se), "ci90": ci90, "p_tost": float(p),
            "equivalent": bool(ci90[0] > -margin and ci90[1] < margin),
            "positive_significant": bool(ci90[0] > 0)}


def main():
    df = pd.read_csv(ROOT / "toxicodynamics/data/df_final_admet.csv")
    y = df['-lgLD50, mol/kg'].values
    groups = df['Butina_clusters'].values
    fp = [f"FP_{i}" for i in range(2048)]
    Xfp = df[fp].fillna(0).values.astype(np.float32)
    Xphys = df[PHYS].apply(pd.to_numeric, errors='coerce').fillna(0).values.astype(np.float32)
    Xstruct = np.hstack([Xfp, Xphys])
    Xdock = df[PROT].clip(upper=0).fillna(df[PROT].clip(upper=0).mean()).values.astype(np.float32)
    admet_have = [c for c in ADMET if c in df.columns]
    Xadmet = df[admet_have].apply(pd.to_numeric, errors='coerce').fillna(0).values.astype(np.float32)
    emb = np.load(ROOT / "toxicodynamics/data/chemberta_mtr_emb.npy").astype(np.float32)
    assert emb.shape[0] == len(df), f"emb {emb.shape} vs df {len(df)}"
    print(f"N={len(df)} struct={Xstruct.shape[1]} emb={emb.shape[1]} admet={len(admet_have)}", flush=True)

    blocks = {
        "fp_struct": Xstruct,
        "fp_struct+dock": np.hstack([Xstruct, Xdock]),
        "fp_struct+admet(posctrl)": np.hstack([Xstruct, Xadmet]),
        "chemberta": emb,
        "chemberta+dock": np.hstack([emb, Xdock]),
    }
    R = {k: [] for k in blocks}
    for rep in range(N_REPEATS):
        for (tr, te) in grouped_folds(groups, N_FOLDS, rep):
            for k, X in blocks.items():
                m = cb().fit(X[tr], y[tr]); R[k].append(r2_score(y[te], m.predict(X[te])))
        print(f"repeat {rep} done", flush=True)

    def ms(a):
        a = np.array(a); return {"mean": float(a.mean()), "ci95": [float(np.percentile(a,2.5)), float(np.percentile(a,97.5))]}
    out = {"R2": {k: ms(v) for k, v in R.items()}}
    fp_s = np.array(R["fp_struct"]); cb_s = np.array(R["chemberta"])
    tf = 1.0 / N_FOLDS   # test fraction per fold -> Nadeau-Bengio correction (matches model_landscape_rigor)
    fp_d = np.array(R["fp_struct+dock"]) - fp_s
    cb_d = np.array(R["chemberta+dock"]) - cb_s
    ad_d = np.array(R["fp_struct+admet(posctrl)"]) - fp_s
    out["stat_note"] = ("increment CIs/TOST use Nadeau-Bengio corrected-resampled-t variance "
                        "(1/n + rho/(1-rho)), rho=test_frac=1/N_FOLDS, for dependent 5x5 repeated-CV "
                        "folds (matches model_landscape_rigor); *_naive variants kept for reference")
    out["fp_dock_increment_TOST"] = tost(fp_d, MARGIN, test_frac=tf)
    out["fp_dock_increment_TOST_naive"] = tost(fp_d, MARGIN)
    out["chemberta_dock_increment_TOST"] = tost(cb_d, MARGIN, test_frac=tf)
    out["chemberta_dock_increment_TOST_naive"] = tost(cb_d, MARGIN)
    out["POSITIVE_CONTROL_admet_increment"] = tost(ad_d, MARGIN, test_frac=tf)
    out["POSITIVE_CONTROL_admet_increment_naive"] = tost(ad_d, MARGIN)
    out["admet_cols_used"] = admet_have
    pd.DataFrame(R).to_csv(OUTD / "representation_controls_allfolds.csv", index=False)   # per-fold R2, for reproducible recompute
    (OUTD / "representation_controls_summary.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
