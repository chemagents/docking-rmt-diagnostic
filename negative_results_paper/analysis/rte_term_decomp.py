"""
Per-term decomposition of the Vina score + its physico-chemical (logP) origin.
Uses the real per-residue Vina term energies (RTE, pesticide GluCl/AChE docking):
each of the 5 Vina terms summed over residues -> per-molecule term total.

Physics tested:
 - Which terms carry the score? Shape/hydrophobic (gauss1/gauss2/hydrophobic) scale
   with molecular size & lipophilicity; H-bond (the term that could encode polar
   specificity) is weak.
 - logP connection: Vina's hydrophobic term rewards burying lipophilic surface, so
   logP drives the favorable gauss/hydrophobic terms -> the 'general binding axis'.
"""
import os, warnings; warnings.filterwarnings('ignore'); os.environ['KMP_DUPLICATE_LIB_OK']='TRUE'
import json, re
from pathlib import Path
import numpy as np, pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors, Crippen
from rdkit import RDLogger; RDLogger.DisableLog('rdApp.*')

ROOT = Path(os.environ.get("DOCKING_RMT_ROOT") or Path(__file__).resolve().parents[2])
OUTD = ROOT / "negative_results_paper/analysis"
FIGD = ROOT / "negative_results_paper/figures"
TERMS = ['gauss1', 'gauss2', 'hydrophobic', 'repulsion', 'hbond']


def main():
    rte = pd.read_csv(ROOT / "Activity/rmt_canpest/features/protein-related/rte.csv")
    cols = [c for c in rte.columns if c != 'ligand_id']
    # aggregate by term: sum all residue features of each term
    term_tot = pd.DataFrame({'ligand_id': rte['ligand_id']})
    for t in TERMS:
        tc = [c for c in cols if c.endswith(f"_e_{t}")]
        term_tot[t] = rte[tc].sum(axis=1)
    # a proxy total Vina score = sum of the attractive terms minus repulsion-ish;
    # for analysis we use the summed magnitude across terms (and per-term contributions)
    term_tot['sum_all_terms'] = term_tot[TERMS].sum(axis=1)

    # molecular descriptors from SMILES (pesticide data.csv)
    data = pd.read_csv(ROOT / "Activity/data.csv")
    smicol = [c for c in data.columns if c.lower() == 'smiles'][0]
    desc = []
    for _, r in data.iterrows():
        m = Chem.MolFromSmiles(str(r[smicol]))
        if m:
            desc.append((r['ligand_id'], m.GetNumHeavyAtoms(), Crippen.MolLogP(m), Descriptors.TPSA(m)))
    D = pd.DataFrame(desc, columns=['ligand_id', 'HeavyAtoms', 'clogP', 'TPSA'])
    M = term_tot.merge(D, on='ligand_id', how='inner').dropna()
    N = len(M)
    print(f"merged {N} molecules with terms + descriptors", flush=True)

    def corr(a, b):
        return float(np.corrcoef(M[a], M[b])[0, 1])

    out = {"N": N, "n_residue_features": len(cols), "terms": TERMS}
    # term magnitude (variance share of the summed score) and correlation with total
    var = {t: float(M[t].var()) for t in TERMS}
    tv = sum(var.values())
    out["term_variance_share"] = {t: var[t] / tv for t in TERMS}
    out["corr_term_vs_sumAll"] = {t: corr(t, 'sum_all_terms') for t in TERMS}
    # physchem connection
    out["corr_term_vs_logP"] = {t: corr(t, 'clogP') for t in TERMS}
    out["corr_term_vs_heavyatoms"] = {t: corr(t, 'HeavyAtoms') for t in TERMS}
    out["corr_term_vs_TPSA"] = {t: corr(t, 'TPSA') for t in TERMS}
    out["corr_sumAll_vs_logP"] = corr('sum_all_terms', 'clogP')
    out["corr_sumAll_vs_heavyatoms"] = corr('sum_all_terms', 'HeavyAtoms')
    out["interpretation"] = ("gauss1/gauss2/hydrophobic (vdW shape + lipophilic burial) carry the "
                             "score and track logP/size; hbond is weak and logP-independent -> the "
                             "potentially-specific polar term cannot lift the rank. logP drives the "
                             "general binding axis via the hydrophobic-burial term.")
    (OUTD / "rte_term_decomp_summary.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))

    # ---- figures ----
    import matplotlib; matplotlib.use("Agg"); import paperstyle as ps; import matplotlib.pyplot as plt
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.3))
    # left: |corr| of each term with logP and size
    x = np.arange(len(TERMS)); w = 0.38
    cl = [abs(out["corr_term_vs_logP"][t]) for t in TERMS]
    ch = [abs(out["corr_term_vs_heavyatoms"][t]) for t in TERMS]
    b1 = a1.bar(x - w/2, cl, w, label="|corr| with logP", color=ps.CLAY)
    b2 = a1.bar(x + w/2, ch, w, label="|corr| with heavy atoms", color=ps.TEAL)
    ps.soft_bars(b1); ps.soft_bars(b2)
    a1.set_xticks(x); a1.set_xticklabels(TERMS, rotation=20)
    a1.set_ylabel("|correlation|")
    ps.polish(a1, title="vdW/hydrophobic terms track logP & size",
              subtitle="H-bond does not")
    a1.legend(loc="upper right")
    # right: logP vs hydrophobic term
    a2.scatter(M['clogP'], M['hydrophobic'], s=6, alpha=0.22, color=ps.TEAL, edgecolor="none")
    r = out["corr_term_vs_logP"]['hydrophobic']
    a2.set_xlabel("clogP"); a2.set_ylabel("hydrophobic term (summed)")
    ps.polish(a2, title="logP drives hydrophobic burial",
              subtitle=f"clogP vs summed hydrophobic term (r={r:.2f})")
    fig.tight_layout(); fig.savefig(FIGD / "vina_term_decomp.png", dpi=300)
    print("WROTE", FIGD / "vina_term_decomp.png")


if __name__ == "__main__":
    main()
