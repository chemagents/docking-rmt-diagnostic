"""
Point 4: bootstrap CI + multiple-testing context for the 'engagement selectivity'
positive result (reviewer #7). Recomputes occupancy theta (same formula as
make_dmpnn.py), the physchem+engagement-controlled partial Spearman of selective
high-affinity binding (max theta) vs lethality, and its bootstrap 95% CI; compares
to promiscuity (breadth) as a null.
"""
import os, warnings; warnings.filterwarnings('ignore'); os.environ['KMP_DUPLICATE_LIB_OK']='TRUE'
import json
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats

ROOT = Path(os.environ.get("DOCKING_RMT_ROOT") or Path(__file__).resolve().parents[2])
OUTD = ROOT / "negative_results_paper/analysis"
PROT = ['1m2z','1pbq','1xoq','2rh1','2vt4','2ydo','2z5x','3b66','3kk6','3ln1','3rze','4djh','4ey7',
        '4iar','4mqs','4n6h','5cxv','5i71','5tvn','5u09','5va1','6cm4','6kpf','6kux','6lqa','6pdj',
        '6x3x','6y1z','7f8y','7kwe','7ljd','7wc9','7xnk','7ym8','8e9y','8ef6','8fhs','8pjk','8st0',
        '8wty','8xvk','8yn3','9eo4','V1A']
PHYS = ['MW, g/mol','logP','tpsa','hbd','hba','rotatable_bonds']
RT = 1.987204e-3*298.15; LN10_RT = np.log(10)*RT
RNG = np.random.default_rng(0)


def resid(a, B):
    """residual of a on design B (with intercept)."""
    B1 = np.column_stack([np.ones(len(a)), B])
    beta, *_ = np.linalg.lstsq(B1, a, rcond=None)
    return a - B1 @ beta


def partial_spearman(x, y, Z):
    """partial Spearman of x,y controlling Z (rank-residualize)."""
    rx = stats.rankdata(x); ry = stats.rankdata(y); rZ = np.apply_along_axis(stats.rankdata, 0, Z)
    ex = resid(rx, rZ); ey = resid(ry, rZ)
    return stats.pearsonr(ex, ey)[0]


def main():
    df = pd.read_csv(ROOT / "toxicodynamics/data/df_final_admet.csv").dropna(
        subset=PROT + PHYS + ['logVDss', 'Fu', '-lgLD50, mol/kg']).reset_index(drop=True)
    dG = df[PROT].clip(upper=0.0).values
    Ki = np.power(10.0, dG / LN10_RT)
    Vd = np.clip(10**df['logVDss'].values, 0.01, 100)
    fu = np.clip(df['Fu'].values/100, 1e-3, 1)
    y = df['-lgLD50, mol/kg'].values
    D = 10.0**(-np.median(y))
    Cf = fu * (D / Vd)
    OCC = Cf[:, None] / (Cf[:, None] + Ki)            # occupancy theta
    max_theta = OCC.max(1)                             # selective high-affinity engagement
    mean_theta = OCC.mean(1)                           # overall engagement
    breadth = (OCC > 0.5).sum(1)                       # promiscuity
    Zphys = df[PHYS].values
    N = len(df)

    # control physchem AND overall engagement (mean theta)
    Zsel = np.column_stack([Zphys, mean_theta])
    rho_sel = partial_spearman(max_theta, y, Zsel)
    rho_breadth = partial_spearman(breadth, y, Zsel)

    # bootstrap CIs
    bs_sel = np.empty(2000); bs_br = np.empty(2000)
    for b in range(2000):
        idx = RNG.integers(0, N, N)
        Zb = np.column_stack([Zphys[idx], mean_theta[idx]])
        bs_sel[b] = partial_spearman(max_theta[idx], y[idx], Zb)
        bs_br[b] = partial_spearman(breadth[idx], y[idx], Zb)

    def ci(a): return [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]
    out = {
        "N": int(N),
        "partial_spearman_selective_maxtheta": {"rho": float(rho_sel), "ci95": ci(bs_sel),
            "excludes_0": bool(np.percentile(bs_sel, 2.5) > 0 or np.percentile(bs_sel, 97.5) < 0)},
        "partial_spearman_promiscuity_breadth": {"rho": float(rho_breadth), "ci95": ci(bs_br),
            "excludes_0": bool(np.percentile(bs_br, 2.5) > 0 or np.percentile(bs_br, 97.5) < 0)},
        "note": "controls physchem (6) AND overall engagement (mean theta); small effect, no causal claim.",
    }
    (OUTD / "occupancy_rho_ci.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
