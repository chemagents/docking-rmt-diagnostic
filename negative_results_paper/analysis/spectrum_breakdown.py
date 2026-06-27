"""
Reviewer #1 (arithmetic): one canonical spectral decomposition for BOTH systems, with a
partition that sums exactly to P:  above lambda+ (signal) + within [lambda-,lambda+]
(noise bulk) + below lambda- (redundant) = P.  Emit JSON + a LaTeX table so text and
figures draw from a single source.
"""
import os, warnings; warnings.filterwarnings('ignore'); os.environ['KMP_DUPLICATE_LIB_OK']='TRUE'
import json
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(os.environ.get("DOCKING_RMT_ROOT") or Path(__file__).resolve().parents[2])
OUTD = ROOT / "negative_results_paper/analysis"
DOCK = ['1m2z','1pbq','1xoq','2rh1','2vt4','2ydo','2z5x','3b66','3kk6','3ln1','3rze','4djh','4ey7',
        '4iar','4mqs','4n6h','5cxv','5i71','5tvn','5u09','5va1','6cm4','6kpf','6kux','6lqa','6pdj',
        '6x3x','6y1z','7f8y','7kwe','7ljd','7wc9','7xnk','7ym8','8e9y','8ef6','8fhs','8pjk','8st0',
        '8wty','8xvk','8yn3','9eo4','V1A']


def decompose(X, label):
    X = X[:, np.nanstd(X, 0) > 1e-9]
    N, P = X.shape
    Z = (X - X.mean(0)) / (X.std(0, ddof=1) + 1e-9)
    ev = np.linalg.eigvalsh((Z.T @ Z) / (N - 1))[::-1]
    ev = np.clip(ev, 0, None)
    q = P / N; lp = (1 + np.sqrt(q))**2; lm = (1 - np.sqrt(q))**2
    n_sig = int((ev > lp).sum())
    n_bulk = int(((ev >= lm) & (ev <= lp)).sum())
    n_red = int((ev < lm).sum())
    assert n_sig + n_bulk + n_red == P, (n_sig, n_bulk, n_red, P)
    eff_dim = float(ev.sum()**2 / (ev**2).sum())
    return {"label": label, "N": N, "P": P, "q": round(q, 4),
            "lambda_plus": round(float(lp), 3), "lambda_minus": round(float(lm), 3),
            "n_signal_above_lp": n_sig, "n_noise_bulk": n_bulk, "n_redundant_below_lm": n_red,
            "var_signal_pct": round(100 * float(ev[:n_sig].sum() / ev.sum()), 1),
            "pc1_pct": round(100 * float(ev[0] / ev.sum()), 1),
            "participation_ratio_eff_dim": round(eff_dim, 2),
            "check_sum": n_sig + n_bulk + n_red}


def main():
    # System 1: 390 RTE on the labeled pesticide set
    rte = pd.read_csv(ROOT / "Activity/rmt_canpest/features/protein-related/rte.csv")
    data = pd.read_csv(ROOT / "Activity/data.csv")
    df1 = rte.merge(data[['ligand_id', 'activity']], on='ligand_id').dropna(subset=['activity'])
    rcols = [c for c in rte.columns if c != 'ligand_id']
    s1 = decompose(df1[rcols].values, "System1_RTE_390")
    # System 2: 44 docking panel
    v4 = pd.read_csv(ROOT / "df_final_v4.csv")
    Xd = v4[DOCK].apply(pd.to_numeric, errors='coerce').clip(upper=0); Xd = Xd.fillna(Xd.mean())
    s2 = decompose(Xd.values, "System2_docking_44")
    out = {"system1": s1, "system2": s2}
    (OUTD / "spectrum_breakdown_summary.json").write_text(json.dumps(out, indent=2))

    # LaTeX table
    def row(s, name):
        return (f"{name} & {s['P']} & {s['n_signal_above_lp']} & {s['n_noise_bulk']} & "
                f"{s['n_redundant_below_lm']} & {s['var_signal_pct']}\\% & "
                f"{s['participation_ratio_eff_dim']} \\\\")
    tex = ("\\begin{tabular}{lcccccc}\n\\toprule\n"
           "Block & $P$ & signal ($>\\lambda_+$) & bulk & redundant ($<\\lambda_-$) & var(signal) & eff.\\ dim.\\ \\\\\n\\midrule\n"
           + row(s1, "System 1 (RTE)") + "\n" + row(s2, "System 2 (docking)") + "\n\\bottomrule\n\\end{tabular}")
    (OUTD / "spectrum_table.tex").write_text(tex)
    print(json.dumps(out, indent=2)); print("\n", tex)


if __name__ == "__main__":
    main()
