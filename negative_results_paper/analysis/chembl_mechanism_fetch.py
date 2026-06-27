"""
B1: build ground-truth (compound -> known panel target) pairs from ChEMBL.
For each of the 44 panel targets (gene->UniProt->ChEMBL target), fetch potent
actives (pChEMBL >= 6; IC50/Ki/Kd/EC50), InChIKey them, intersect with our 12,651
compounds (identifiers.csv). Output: mie_ground_truth.csv (ligand_id, panel_pdb, gene).
"""
import json, time
import os
from pathlib import Path
import numpy as np, pandas as pd
import requests
from rdkit import Chem
from rdkit import RDLogger; RDLogger.DisableLog('rdApp.*')

ROOT = Path(os.environ.get("DOCKING_RMT_ROOT") or Path(__file__).resolve().parents[2])
OUTD = ROOT / "negative_results_paper/analysis"
BASE = "https://www.ebi.ac.uk/chembl/api/data"

# gene -> (panel_pdb, UniProt accession(s))
PANEL = {
 'NR3C1':('1m2z',['P04150']),'GRIN1':('1pbq',['Q05586']),'PDE4D':('1xoq',['Q08499']),
 'ADRB2':('2rh1',['P07550']),'ADRB1':('2vt4',['P08588']),'ADORA2A':('2ydo',['P29274']),
 'MAOA':('2z5x',['P21397']),'AR':('3b66',['P10275']),'PTGS1':('3kk6',['P23219']),
 'PTGS2':('3ln1',['P35354']),'HRH1':('3rze',['P35367']),'OPRK1':('4djh',['P41145']),
 'ACHE':('4ey7',['P22303']),'HTR1B':('4iar',['P28222']),'CHRM2':('4mqs',['P08172']),
 'OPRD1':('4n6h',['P41143']),'CHRM1':('5cxv',['P11229']),'SLC6A4':('5i71',['P31645']),
 'HTR2B':('5tvn',['P41595']),'CNR1':('5u09',['P21554']),'KCNH2':('5va1',['Q12809']),
 'DRD2':('6cm4',['P14416']),'CNR2':('6kpf',['P34972']),'ADRA2A':('6kux',['P08913']),
 'SCN5A':('6lqa',['Q14524']),'LCK':('6pdj',['P06239']),'GABRA1':('6x3x',['P14867']),
 'HTR3A':('6y1z',['P46098']),'CCKAR':('7f8y',['P32238']),'PDE3A':('7kwe',['Q14432']),
 'DRD1':('7ljd',['P21728']),'HTR2A':('7wc9',['P28223']),'KCNQ1':('7xnk',['P51787']),
 'ADRA1A':('7ym8',['P35348']),'CHRM3':('8e9y',['P20309']),'OPRM1':('8ef6',['P35372']),
 'CACNA1C':('8fhs',['Q13936']),'HTR1A':('8pjk',['P08908']),'CHRNA4':('8st0',['P43681','P02708']),
 'SLC6A2':('8wty',['P23975']),'EDNRA':('8xvk',['P25101']),'HRH2':('8yn3',['P25021']),
 'SLC6A3':('9eo4',['Q01959']),'AVPR1A':('V1A',['P37288']),
}


def get_target_ids(acc):
    ids = []
    try:
        r = requests.get(f"{BASE}/target.json?target_components__accession={acc}&limit=20", timeout=40)
        for t in r.json().get("targets", []):
            if t.get("target_type") == "SINGLE PROTEIN":
                ids.append(t["target_chembl_id"])
    except Exception as e:
        print("  target lookup error", acc, e, flush=True)
    return ids


def fetch_actives(tid, max_pages=30):
    smis = []
    url = (f"{BASE}/activity.json?target_chembl_id={tid}&pchembl_value__gte=6"
           f"&standard_type__in=IC50,Ki,Kd,EC50&limit=1000&only=canonical_smiles,pchembl_value")
    for _ in range(max_pages):
        try:
            j = requests.get(url, timeout=50).json()
        except Exception as e:
            print("  activity error", tid, e, flush=True); break
        for a in j.get("activities", []):
            s = a.get("canonical_smiles")
            if s: smis.append(s)
        nxt = j.get("page_meta", {}).get("next")
        if not nxt: break
        url = "https://www.ebi.ac.uk" + nxt; time.sleep(0.15)
    return smis


def ik(smi):
    m = Chem.MolFromSmiles(str(smi)); return Chem.MolToInchiKey(m) if m else None


def main():
    ids = pd.read_csv(ROOT / "toxicodynamics/data/identifiers.csv")
    our_ik = ids.dropna(subset=['InChIKey']).set_index('InChIKey')['ligand_id']
    our_ikset = set(our_ik.index)
    print(f"our compounds with InChIKey: {len(our_ikset)}", flush=True)

    rows = []
    target_meta = {}
    for gene, (pdb, accs) in PANEL.items():
        tids = []
        for acc in accs: tids += get_target_ids(acc)
        tids = list(dict.fromkeys(tids))
        smis = []
        for tid in tids[:2]:
            smis += fetch_actives(tid)
        iks = set(filter(None, (ik(s) for s in set(smis))))
        hits = iks & our_ikset
        target_meta[pdb] = {"gene": gene, "chembl_targets": tids, "n_actives_unique_ik": len(iks),
                            "n_overlap_our_set": len(hits)}
        for k in hits:
            lid = our_ik[k]
            if np.ndim(lid) > 0:   # duplicate InChIKey -> take first
                lid = lid.iloc[0]
            rows.append({"ligand_id": lid, "panel_pdb": pdb, "gene": gene, "inchikey": k})
        print(f"{gene:8s} {pdb} tids={tids[:2]} actives={len(iks)} overlap={len(hits)}", flush=True)

    gt = pd.DataFrame(rows).drop_duplicates(['ligand_id', 'panel_pdb'])
    gt.to_csv(OUTD / "mie_ground_truth.csv", index=False)
    summary = {"n_pairs": int(len(gt)),
               "n_compounds_with_known_panel_target": int(gt['ligand_id'].nunique()),
               "pairs_per_target": gt['panel_pdb'].value_counts().to_dict(),
               "target_meta": target_meta}
    (OUTD / "chembl_groundtruth_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nGROUND TRUTH: {len(gt)} pairs, {gt['ligand_id'].nunique()} unique compounds across "
          f"{gt['panel_pdb'].nunique()} targets")


if __name__ == "__main__":
    main()
