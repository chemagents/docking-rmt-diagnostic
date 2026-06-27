"""
Point 2b: experimental hERG (ChEMBL CHEMBL240) docking-vs-fingerprint test.
Fetches CHEMBL240 activities with pChEMBL, maps to our compounds by InChIKey,
binarizes (active = pChEMBL >= 6, i.e. IC50 <= 1 uM), and tests whether docking
(panel + hERG-5va1) beats Morgan fingerprints on EXPERIMENTAL labels.
Underpowered (~hundreds of compounds) -> reported with wide CIs.
"""
import json, time
import os
from pathlib import Path
import numpy as np, pandas as pd
import requests
from rdkit import Chem
from sklearn.model_selection import StratifiedKFold
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

ROOT = Path(os.environ.get("DOCKING_RMT_ROOT") or Path(__file__).resolve().parents[2])
OUTD = ROOT / "negative_results_paper/analysis"
API = "https://www.ebi.ac.uk/chembl/api/data/activity.json"
PROT = ['1m2z','1pbq','1xoq','2rh1','2vt4','2ydo','2z5x','3b66','3kk6','3ln1','3rze','4djh','4ey7',
        '4iar','4mqs','4n6h','5cxv','5i71','5tvn','5u09','5va1','6cm4','6kpf','6kux','6lqa','6pdj',
        '6x3x','6y1z','7f8y','7kwe','7ljd','7wc9','7xnk','7ym8','8e9y','8ef6','8fhs','8pjk','8st0',
        '8wty','8xvk','8yn3','9eo4','V1A']


def fetch_herg(max_pages=60):
    rows = []
    url = (f"{API}?target_chembl_id=CHEMBL240&pchembl_value__isnull=false"
           f"&limit=1000&only=canonical_smiles,pchembl_value,standard_type,standard_value")
    for _ in range(max_pages):
        try:
            r = requests.get(url, timeout=40)
            r.raise_for_status(); j = r.json()
        except Exception as e:
            print("fetch error:", e, flush=True); break
        for a in j.get("activities", []):
            smi = a.get("canonical_smiles"); pc = a.get("pchembl_value")
            if smi and pc is not None:
                rows.append((smi, float(pc)))
        nxt = j.get("page_meta", {}).get("next")
        if not nxt:
            break
        url = "https://www.ebi.ac.uk" + nxt
        time.sleep(0.2)
    print(f"fetched {len(rows)} hERG activity rows", flush=True)
    return rows


def inchikey(smi):
    m = Chem.MolFromSmiles(smi)
    return Chem.MolToInchiKey(m) if m else None


def main():
    out = {"endpoint": "experimental hERG (ChEMBL CHEMBL240)"}
    rows = fetch_herg()
    if len(rows) < 50:
        out["status"] = "fetch failed or too few rows; hERG test not run"
        (OUTD / "herg_test_summary.json").write_text(json.dumps(out, indent=2))
        print(json.dumps(out, indent=2)); return

    ch = pd.DataFrame(rows, columns=["smiles", "pchembl"])
    ch["ik"] = ch["smiles"].map(inchikey)
    ch = ch.dropna(subset=["ik"]).groupby("ik", as_index=False)["pchembl"].median()
    out["n_chembl_unique_inchikey"] = int(len(ch))

    ids = pd.read_csv(ROOT / "toxicodynamics/data/identifiers.csv")
    ikcol = [c for c in ids.columns if "InChIKey" in c or "inchikey" in c.lower()][0]
    ids = ids.rename(columns={ikcol: "ik"})
    merged = ids.merge(ch, on="ik", how="inner")
    out["n_overlap_with_our_set"] = int(len(merged))

    da = pd.read_csv(ROOT / "toxicodynamics/data/df_final_admet.csv")
    fp = [f"FP_{i}" for i in range(2048)]
    da = da[["ligand_id"] + PROT + fp]
    d = merged.merge(da, on="ligand_id", how="inner").dropna(subset=PROT)
    d["active"] = (d["pchembl"] >= 6).astype(int)
    out["n_modelable"] = int(len(d)); out["n_active"] = int(d["active"].sum())
    if len(d) < 60 or d["active"].sum() < 10 or (len(d) - d["active"].sum()) < 10:
        out["status"] = f"underpowered after join (n={len(d)}, pos={int(d['active'].sum())}); descriptive only"
        (OUTD / "herg_test_summary.json").write_text(json.dumps(out, indent=2))
        print(json.dumps(out, indent=2)); return

    y = d["active"].values
    Xdock = d[PROT].clip(upper=0).fillna(d[PROT].clip(upper=0).mean()).values
    Xfp = d[fp].values
    feats = {"dock": Xdock, "fp": Xfp, "fp+dock": np.hstack([Xfp, Xdock])}
    aucs = {k: [] for k in feats}
    # repeated stratified CV
    for seed in range(5):
        skf = StratifiedKFold(5, shuffle=True, random_state=seed)
        for tr, te in skf.split(Xfp, y):
            for k, X in feats.items():
                m = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.06, random_state=0).fit(X[tr], y[tr])
                aucs[k].append(roc_auc_score(y[te], m.predict_proba(X[te])[:, 1]))
    def ms(a):
        a = np.array(a); return {"mean": float(a.mean()), "ci95": [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]}
    out["AUC"] = {k: ms(v) for k, v in aucs.items()}
    out["dAUC_dock_over_fp_mean"] = float(np.mean(np.array(aucs["fp+dock"]) - np.array(aucs["fp"])))
    out["status"] = "ok"
    (OUTD / "herg_test_summary.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
