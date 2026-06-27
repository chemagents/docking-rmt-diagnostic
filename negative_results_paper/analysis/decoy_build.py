"""
Property-matched decoy-enrichment benchmark (reviewer #3, part 1: build sets).
For each target: sample known actives (ChEMBL pChEMBL>=6.5), fetch their SMILES, and for
each active draw property-matched but topologically dissimilar decoys from the 12,651
acute-tox background (presumed inactive for these aminergic/enzyme/nuclear targets).
Output one ligand table per target: id, smiles, label (active/decoy).
"""
import os, time, json, urllib.request, urllib.parse
from pathlib import Path
import numpy as np, pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors as D, AllChem, DataStructs
from rdkit import RDLogger; RDLogger.DisableLog('rdApp.*')

ROOT = Path(os.environ.get("DOCKING_RMT_ROOT") or Path(__file__).resolve().parents[2])
OUTD = ROOT / "negative_results_paper/analysis"
SET = OUTD / "decoy_sets"; SET.mkdir(exist_ok=True)
TARGETS = json.load(open(OUTD / "decoy_targets.json"))   # all 42 panel targets with >=20 actives
N_ACT = 25
N_DEC = 3               # decoys per active
RNG = np.random.default_rng(0)


def fetch_smiles(ik):
    try:
        url = f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/inchikey/{ik}/property/SMILES/JSON"
        with urllib.request.urlopen(url, timeout=20) as r:
            d = json.load(r)
        return d["PropertyTable"]["Properties"][0]["SMILES"]
    except Exception:
        return None


def physchem(smi):
    m = Chem.MolFromSmiles(str(smi))
    if not m: return None
    return dict(mol=m, MW=D.MolWt(m), logP=D.MolLogP(m), HBD=D.NumHDonors(m),
                HBA=D.NumHAcceptors(m), ROT=D.NumRotatableBonds(m),
                fp=AllChem.GetMorganFingerprintAsBitVect(m, 2, 2048))


def main():
    exp = pd.read_csv(OUTD / "chembl_affinity_long.csv")
    bg = pd.read_csv(ROOT / "df_final_v4.csv")
    bgsmi = bg['Cleaned SMILES'].astype(str).tolist()
    # precompute background physchem + fp once
    print("computing background descriptors...", flush=True)
    BG = []
    for i, smi in enumerate(bgsmi):
        pc = physchem(smi)
        if pc: BG.append((i, smi, pc))
    BGarr = np.array([[b[2]['MW'], b[2]['logP'], b[2]['HBD'], b[2]['HBA'], b[2]['ROT']] for b in BG])
    print(f"background usable: {len(BG)}", flush=True)

    smi_cache = {}
    for pdb, gene in TARGETS.items():
        acts = (exp[(exp.pdb == pdb) & (exp.pchembl >= 6.5)]
                .sort_values('pchembl', ascending=False).inchikey.unique())
        rows = []
        used_dec = set()
        n_ok = 0
        for ik in acts:
            if n_ok >= N_ACT: break
            smi = smi_cache.get(ik) or fetch_smiles(ik); time.sleep(0.12)
            smi_cache[ik] = smi
            pc = physchem(smi) if smi else None
            if not pc: continue
            # property window + dissimilarity
            win = (np.abs(BGarr[:, 0] - pc['MW']) <= 25) & (np.abs(BGarr[:, 1] - pc['logP']) <= 0.6) & \
                  (np.abs(BGarr[:, 2] - pc['HBD']) <= 1) & (np.abs(BGarr[:, 3] - pc['HBA']) <= 2) & \
                  (np.abs(BGarr[:, 4] - pc['ROT']) <= 2)
            cand = [j for j in np.where(win)[0] if BG[j][0] not in used_dec]
            RNG.shuffle(cand)
            picked = []
            for j in cand:
                if DataStructs.TanimotoSimilarity(pc['fp'], BG[j][2]['fp']) < 0.35:
                    picked.append(j); used_dec.add(BG[j][0])
                if len(picked) >= N_DEC: break
            if len(picked) < max(2, N_DEC - 1):
                continue   # require enough decoys to keep the ratio honest
            rows.append({"id": f"act_{n_ok}", "smiles": smi, "label": "active"})
            for k, j in enumerate(picked):
                rows.append({"id": f"dec_{n_ok}_{k}", "smiles": BG[j][1], "label": "decoy"})
            n_ok += 1
        df = pd.DataFrame(rows)
        df.to_csv(SET / f"{pdb}.csv", index=False)
        print(f"{pdb} {gene}: {n_ok} actives, {sum(df.label=='decoy')} decoys", flush=True)
    print("DONE")


if __name__ == "__main__":
    main()
