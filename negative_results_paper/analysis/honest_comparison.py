"""
Phase D (definitive / 'honest run'): docking vs experimental effective rank on the
IDENTICAL compounds and IDENTICAL targets -- removes the different-chemistry caveat.
Dense co-measured cluster of 6 aminergic antitargets (hERG, D2, 5-HT2A, 5-HT1A, H1,
a1A) where ~77 ChEMBL compounds have >=80% experimental coverage. We dock those same
compounds against the same 6 targets (smina, vina scoring) and compare the effective
rank of the docking panel vs the experimental affinity panel on the same matrix shape.
(Conservative: a co-measured cluster is MORE correlated than the full 44-panel.)
"""
import os, subprocess, time, json
from pathlib import Path
import numpy as np, pandas as pd
import requests
from rdkit import Chem
from rdkit import RDLogger; RDLogger.DisableLog('rdApp.*')

ROOT = Path(os.environ.get("DOCKING_RMT_ROOT") or Path(__file__).resolve().parents[2])
OUTD = ROOT / "negative_results_paper/analysis"
RECD = ROOT / "toxicodynamics/data/receptors"
SMINA = str(Path.home() / "miniconda3/envs/dock/bin/smina")
OBABEL = str(Path.home() / "Library/Python/3.13/bin/obabel")
WORK = Path(os.environ.get("REPRO_TMPDIR", "/tmp")) / "tmp" / "honest"
WORK.mkdir(parents=True, exist_ok=True)
TARGETS = ['5va1', '6cm4', '7wc9', '8pjk', '3rze', '7ym8']
COV = 0.8
EXHAUST = 8


def pubchem_smiles(ik):
    try:
        u = f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/inchikey/{ik}/property/SMILES/JSON"
        j = requests.get(u, timeout=30).json()
        return j["PropertyTable"]["Properties"][0]["SMILES"]
    except Exception:
        return None


def prep(smi, p):
    if p.exists() and p.stat().st_size > 0:
        return True
    subprocess.run([OBABEL, f"-:{smi}", "-O", str(p), "--gen3d", "--partialcharge", "gasteiger"],
                   capture_output=True, text=True, timeout=120)
    return p.exists() and p.stat().st_size > 0


def dock(receptor, ligand, box, outp):
    cmd = [SMINA, "--receptor", str(receptor), "--ligand", str(ligand),
           "--center_x", str(box[0]), "--center_y", str(box[1]), "--center_z", str(box[2]),
           "--size_x", str(box[3]), "--size_y", str(box[4]), "--size_z", str(box[5]),
           "--scoring", "vina", "--exhaustiveness", str(EXHAUST), "--num_modes", "1",
           "--cpu", "4", "--out", str(outp)]
    try:
        subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    except Exception:
        return None
    if outp.exists():
        for line in open(outp):
            if "minimizedAffinity" in line:
                return float(line.split()[-1])
    return None


def eff_pc1(M):
    Z = (M - M.mean(0)) / (M.std(0, ddof=1) + 1e-9)
    C = (Z.values.T @ Z.values) / (len(M) - 1)
    ev = np.clip(np.linalg.eigvalsh(C), 0, None)[::-1]
    return float(ev.sum()**2 / (ev**2).sum()), float(ev[0] / ev.sum())


def main():
    boxes = pd.read_csv(OUTD / "docking_boxes.csv").set_index("pdb")
    long = pd.read_csv(OUTD / "chembl_affinity_long.csv")
    M = long.pivot_table(index="inchikey", columns="pdb", values="pchembl")[TARGETS]
    cov = M.notna().sum(1)
    cmpds = M[cov >= COV * len(TARGETS)]
    print(f"{len(cmpds)} compounds with >=80% coverage of {len(TARGETS)} targets", flush=True)

    # fetch SMILES (PubChem by InChIKey)
    smiles = {}
    for ik in cmpds.index:
        s = pubchem_smiles(ik)
        if s:
            smiles[ik] = s
        time.sleep(0.18)
    print(f"got SMILES for {len(smiles)} compounds", flush=True)

    # prep + dock
    ligp = {ik: WORK / f"lig_{i}.pdbqt" for i, ik in enumerate(smiles)}
    ok = {ik: p for ik, p in ligp.items() if prep(smiles[ik], p)}
    print(f"prepped {len(ok)} ligands", flush=True)

    recs = []; t0 = time.time(); csvp = OUTD / "honest_dock_scores.csv"
    for ti, tgt in enumerate(TARGETS):
        b = boxes.loc[tgt]; box = [b.center_x, b.center_y, b.center_z, b.size_x, b.size_y, b.size_z]
        rec = RECD / f"{tgt}_clean.pdbqt"
        for ik, lp in ok.items():
            s = dock(rec, lp, box, WORK / f"o_{ik}_{tgt}.pdbqt")
            recs.append({"inchikey": ik, "target": tgt, "dock": s})
        pd.DataFrame(recs).to_csv(csvp, index=False)
        print(f"[{ti+1}/{len(TARGETS)}] {tgt} {(time.time()-t0)/60:.1f}min", flush=True)

    D = pd.DataFrame(recs).pivot_table(index="inchikey", columns="target", values="dock")
    D = D[TARGETS].dropna(axis=0, how="any")
    E = M.loc[D.index, TARGETS]                       # experimental, SAME compounds & targets
    E = E.fillna(E.median())                           # impute the <20% missing experimental cells
    out = {"targets": TARGETS, "n_compounds": int(len(D)),
           "note": "same compounds & same 6 co-measured targets; docking complete, experimental >=80% then median-imputed"}
    if len(D) >= 12:
        er_d, pc_d = eff_pc1(D); er_e, pc_e = eff_pc1(E)
        Zd = (D - D.mean(0)) / D.std(0, ddof=1); Ze = (E - E.mean(0)) / E.std(0, ddof=1)
        iu = np.triu_indices(len(TARGETS), 1)
        out["docking"] = {"eff_rank": er_d, "pc1_frac": pc_d,
                          "mean_abs_offdiag_corr": float(np.abs(np.corrcoef(Zd.values, rowvar=False)[iu]).mean())}
        out["experimental"] = {"eff_rank": er_e, "pc1_frac": pc_e,
                               "mean_abs_offdiag_corr": float(np.abs(np.corrcoef(Ze.values, rowvar=False)[iu]).mean())}
    (OUTD / "honest_comparison_summary.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
