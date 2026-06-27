"""
A1: RMT representation-dimensionality ATLAS.
Apply the effective-rank diagnostic to every descriptor block on the SAME LD50
molecules (df_final_admet, N=12651), so 'docking is uniquely low-rank' becomes a
measured comparison, not an assertion. Also ships rmt_report(X) as a reusable tool.
"""
import os, warnings; warnings.filterwarnings('ignore'); os.environ['KMP_DUPLICATE_LIB_OK']='TRUE'
import json
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(os.environ.get("DOCKING_RMT_ROOT") or Path(__file__).resolve().parents[2])
OUTD = ROOT / "negative_results_paper/analysis"
FIGD = ROOT / "negative_results_paper/figures"
RNG = np.random.default_rng(0)

DOCK = ['1m2z','1pbq','1xoq','2rh1','2vt4','2ydo','2z5x','3b66','3kk6','3ln1','3rze','4djh','4ey7',
        '4iar','4mqs','4n6h','5cxv','5i71','5tvn','5u09','5va1','6cm4','6kpf','6kux','6lqa','6pdj',
        '6x3x','6y1z','7f8y','7kwe','7ljd','7wc9','7xnk','7ym8','8e9y','8ef6','8fhs','8pjk','8st0',
        '8wty','8xvk','8yn3','9eo4','V1A']
PHYS = ['MW, g/mol','logP','tpsa','hbd','hba','rotatable_bonds','volume']
ADMET = ['logS','logD','caco2','MDCK','PAMPA','pgp_inh','pgp_sub','hia','f20','f30','f50','BBB',
         'PPB','logVDss','Fu','cl-plasma','t0.5','BCRP','OATP1B1','OATP1B3','MRP1','DILI',
         'CYP1A2-inh','CYP2C19-inh','CYP2C9-inh','CYP2D6-inh','CYP3A4-inh','CYP2C9-sub','CYP2D6-sub',
         'CYP3A4-sub','BCF','IGC50','LC50','LC50DM','NR-AhR','SR-MMP','Ames','Carcinogenicity']


def rmt_report(X, n_boot=300, do_parallel=True, n_perm=300, seed=0):
    """Reusable diagnostic for a descriptor block X (N x P). Returns a dict."""
    rng = np.random.default_rng(seed)
    X = np.asarray(X, float)
    sd = X.std(0, ddof=1); keep = sd > 1e-9
    X = X[:, keep]
    N, P = X.shape
    q = P / N
    lam_plus = (1 + np.sqrt(q)) ** 2
    Z = (X - X.mean(0)) / X.std(0, ddof=1)
    ev = np.linalg.eigvalsh((Z.T @ Z) / (N - 1))[::-1]
    tot = ev.sum()
    eff = float(tot**2 / (ev**2).sum())
    out = {"N": int(N), "P_used": int(P), "q": float(q), "lambda_plus": float(lam_plus),
           "n_above_MP": int((ev > lam_plus).sum()), "pc1_frac": float(ev[0] / tot),
           "eff_rank": eff, "eff_rank_per_P": float(eff / P)}
    # parallel analysis (only for tractable P)
    if do_parallel and P <= 600:
        top = np.zeros((n_perm, P))
        for r in range(n_perm):
            Xp = np.empty_like(X)
            for j in range(P):
                Xp[:, j] = X[rng.permutation(N), j]
            Zp = (Xp - Xp.mean(0)) / Xp.std(0, ddof=1)
            top[r] = np.linalg.eigvalsh((Zp.T @ Zp) / (N - 1))[::-1]
        out["n_above_parallel_analysis"] = int((ev > np.percentile(top, 95, axis=0)).sum())
    # bootstrap eff-rank CI
    if n_boot:
        be = np.empty(n_boot)
        for b in range(n_boot):
            idx = rng.integers(0, N, N)
            Zb = (X[idx] - X[idx].mean(0)) / (X[idx].std(0, ddof=1) + 1e-12)
            evb = np.linalg.eigvalsh((Zb.T @ Zb) / (N - 1))
            be[b] = evb.sum()**2 / (evb**2).sum()
        out["eff_rank_ci95"] = [float(np.percentile(be, 2.5)), float(np.percentile(be, 97.5))]
    return out


def main():
    df = pd.read_csv(ROOT / "toxicodynamics/data/df_final_admet.csv")
    N = len(df)
    blocks = {}
    blocks["physchem"] = df[PHYS].apply(pd.to_numeric, errors='coerce').fillna(0).values
    blocks["docking(44)"] = df[DOCK].clip(upper=0).fillna(df[DOCK].clip(upper=0).mean()).values
    admet_have = [c for c in ADMET if c in df.columns]
    blocks["ADMET"] = df[admet_have].apply(pd.to_numeric, errors='coerce').fillna(0).values
    blocks["MorganFP(2048)"] = df[[f"FP_{i}" for i in range(2048)]].fillna(0).values.astype(np.float32)
    emb = np.load(ROOT / "toxicodynamics/data/chemberta_mtr_emb.npy")
    if emb.shape[0] == N:
        blocks["ChemBERTa(384)"] = emb
    # RDKit 2D descriptors computed from SMILES
    try:
        from rdkit import Chem
        from rdkit.Chem import Descriptors
        from rdkit.ML.Descriptors import MoleculeDescriptors
        names = [d[0] for d in Descriptors._descList]
        calc = MoleculeDescriptors.MolecularDescriptorCalculator(names)
        X = np.full((N, len(names)), np.nan)
        for i, smi in enumerate(df['Cleaned SMILES'].values):
            m = Chem.MolFromSmiles(str(smi))
            if m is not None:
                X[i] = calc.CalcDescriptors(m)
        X = np.nan_to_num(X[:, np.isfinite(X).all(0)])
        blocks[f"RDKit2D({X.shape[1]})"] = X
        print("RDKit2D computed:", X.shape, flush=True)
    except Exception as e:
        print("RDKit2D skipped:", e, flush=True)

    table = {}
    for name, X in blocks.items():
        nb = 300 if X.shape[1] <= 600 else (150 if X.shape[1] <= 2100 else 30)
        rep = rmt_report(X, n_boot=nb, seed=0)
        table[name] = rep
        print(f"{name:18s} P={rep['P_used']:5d} eff_rank={rep['eff_rank']:7.2f} "
              f"({100*rep['eff_rank_per_P']:.1f}% of P) PC1={100*rep['pc1_frac']:.1f}% "
              f"n_MP={rep['n_above_MP']}", flush=True)

    # RTE block: reuse existing pooled result (too big to bootstrap here)
    rte = ROOT / "negative_results_paper/analysis/rmt_residue_pooled_summary.json"
    if rte.exists():
        d = json.load(open(rte))["pooled"]
        table["RTE_residue(7168)"] = {"N": d["N"], "P_used": d["n_residues_kept"], "q": d["q"],
            "lambda_plus": d["lambda_plus"], "n_above_MP": d["n_signal"], "pc1_frac": d["pc1_frac"],
            "eff_rank": d["eff_rank_PR"], "eff_rank_per_P": d["eff_rank_PR"]/d["n_residues_kept"],
            "note": "from rmt_residue_pooled_summary.json"}

    (OUTD / "rmt_atlas_summary.json").write_text(json.dumps(table, indent=2))

    # ---- figure: effective rank vs nominal P (log-log), highlight docking ----
    import matplotlib; matplotlib.use("Agg")
    import paperstyle as ps; import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7.6, 5))
    # per-label offsets to avoid overlap (points text), keyed by substring
    off = {"docking": (8, -12), "ChemBERTa": (8, -13), "RDKit2D": (8, 7),
           "physchem": (8, 4), "ADMET": (8, 5), "MorganFP": (8, 6), "RTE_residue": (-8, 8)}
    for name, r in table.items():
        P = r["P_used"]; eff = r["eff_rank"]
        is_dock = "docking" in name
        ax.scatter(P, eff, s=95 if is_dock else 62,
                   color=ps.CLAY if is_dock else ps.TEAL, zorder=3,
                   edgecolor="white", linewidth=0.7)
        dx, dy = next((v for k, v in off.items() if k in name), (7, 5))
        ha = "right" if dx < 0 else "left"
        ax.annotate(name, (P, eff), textcoords="offset points", xytext=(dx, dy),
                    fontsize=9, color=ps.INK, ha=ha)
    xs = np.array([5, 8000])
    ax.plot(xs, xs, "--", color=ps.MUTED, lw=1.1, label="eff. rank = P (no redundancy)")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("nominal dimension P"); ax.set_ylabel("participation-ratio effective rank")
    ps.polish(ax, ygrid=True, xgrid=True,
              title="Docking collapses to effective rank ~2",
              subtitle="Participation-ratio effective rank vs nominal dimension, same LD50 molecules")
    ax.legend(loc="upper left")
    fig.tight_layout(); fig.savefig(FIGD / "rmt_atlas.png", dpi=300)
    print("WROTE", FIGD / "rmt_atlas.png")
    print(json.dumps(table, indent=2))


if __name__ == "__main__":
    main()
