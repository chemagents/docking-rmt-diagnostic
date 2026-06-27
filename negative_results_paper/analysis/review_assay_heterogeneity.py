"""
Reviewer round 2, comment (2): the experimental affinity comparison must not conflate
biological dimensionality with assay heterogeneity. We (a) re-fetch ChEMBL keeping the
assay metadata and recompute the experimental effective rank on curated subsets
(Ki/Kd binding only; IC50/EC50 only; human-only; binding-assay high-quality), and
(b) run a noise-injection calibration: add realistic isotropic measurement noise to the
low-rank docking matrix and measure how much the effective rank inflates -- quantifying
how much of the experimental 5-6 could be measurement noise rather than target signal.
"""
import os, warnings, time; warnings.filterwarnings('ignore'); os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
import json
from pathlib import Path
import numpy as np, pandas as pd
import requests
from sklearn.impute import KNNImputer
from rdkit import Chem
from rdkit import RDLogger; RDLogger.DisableLog('rdApp.*')

ROOT = Path(os.environ.get("DOCKING_RMT_ROOT") or Path(__file__).resolve().parents[2])
OUTD = ROOT / "negative_results_paper/analysis"
BASE = "https://www.ebi.ac.uk/chembl/api/data"
DOCK = ['1m2z','1pbq','1xoq','2rh1','2vt4','2ydo','2z5x','3b66','3kk6','3ln1','3rze','4djh','4ey7',
        '4iar','4mqs','4n6h','5cxv','5i71','5tvn','5u09','5va1','6cm4','6kpf','6kux','6lqa','6pdj',
        '6x3x','6y1z','7f8y','7kwe','7ljd','7wc9','7xnk','7ym8','8e9y','8ef6','8fhs','8pjk','8st0',
        '8wty','8xvk','8yn3','9eo4','V1A']
RNG = np.random.default_rng(0)


def eff_rank(ev):
    ev = np.clip(np.asarray(ev, float), 0, None)
    return float(ev.sum() ** 2 / (ev ** 2).sum())


def spectrum(X):
    X = np.asarray(X, float)
    X = X[:, np.nanstd(X, 0) > 1e-9]
    Z = (X - X.mean(0)) / (X.std(0, ddof=1) + 1e-12)
    ev = np.linalg.eigvalsh((Z.T @ Z) / (len(X) - 1))[::-1]
    return np.clip(ev, 0, None)


def er_pc1(X):
    ev = spectrum(X); return eff_rank(ev), float(ev[0] / ev.sum())


def ik(s):
    m = Chem.MolFromSmiles(str(s)); return Chem.MolToInchiKey(m) if m else None


def fetch_with_meta(tid, max_pages=40):
    rows = []
    url = (f"{BASE}/activity.json?target_chembl_id={tid}&pchembl_value__isnull=false"
           f"&standard_type__in=IC50,Ki,Kd,EC50&limit=1000"
           f"&only=canonical_smiles,pchembl_value,standard_type,assay_type,target_organism")
    for _ in range(max_pages):
        try:
            j = requests.get(url, timeout=60).json()
        except Exception as e:
            print("  err", tid, e, flush=True); break
        for a in j.get("activities", []):
            s = a.get("canonical_smiles"); pc = a.get("pchembl_value")
            if s and pc is not None:
                rows.append((s, float(pc), a.get("standard_type"),
                             a.get("assay_type"), a.get("target_organism")))
        nxt = j.get("page_meta", {}).get("next")
        if not nxt: break
        url = "https://www.ebi.ac.uk" + nxt; time.sleep(0.1)
    return rows


def build_block(long, types=None, organism=None, assay=None, min_targets=8, min_per_target=30):
    sub = long
    if types is not None: sub = sub[sub.standard_type.isin(types)]
    if organism is not None: sub = sub[sub.target_organism == organism]
    if assay is not None: sub = sub[sub.assay_type.isin(assay)]
    if len(sub) == 0: return None
    M = sub.pivot_table(index='inchikey', columns='pdb', values='pchembl', aggfunc='median')
    dense = M[M.notna().sum(1) >= min_targets]
    dense = dense.loc[:, dense.notna().sum(0) >= min_per_target]
    if dense.shape[0] < 30 or dense.shape[1] < 4: return {"n_compounds": int(dense.shape[0]),
                                                          "n_targets": int(dense.shape[1]), "note": "too sparse"}
    knn = KNNImputer(n_neighbors=5).fit_transform(dense.values)
    er, pc1 = er_pc1(knn)
    return {"n_compounds": int(dense.shape[0]), "n_targets": int(dense.shape[1]),
            "eff_rank_KNN": er, "pc1_frac": pc1, "missing_frac": float(1 - dense.notna().values.mean())}


def noise_injection():
    """Add isotropic Gaussian noise to the matched-22 docking matrix; measure eff-rank growth."""
    df = pd.read_csv(ROOT / "df_final_v4.csv", usecols=lambda c: c in DOCK)
    X = df[DOCK].apply(pd.to_numeric, errors='coerce').clip(upper=0)
    X = X.fillna(X.mean()).values
    # use the 22 matched targets (same as the experimental dense block where available)
    matched = json.load(open(OUTD / "review_matched_exp_docking_summary.json"))["matched_docking_targets"]
    cols = [DOCK.index(t) for t in matched if t in DOCK]
    Xm = X[:, cols]
    Zm = (Xm - Xm.mean(0)) / Xm.std(0, ddof=1)        # standardized (unit-variance columns)
    base_er = er_pc1(Xm)[0]
    out = {"base_eff_rank": base_er, "n_targets": len(cols), "sweep": {}}
    # noise sigma in units of column SD (so sigma=0.5 == 0.5 SD of the docking score)
    for sig in [0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0]:
        ers = []
        for _ in range(30):
            Zn = Zm + RNG.normal(0, sig, Zm.shape)
            ers.append(er_pc1(Zn)[0])
        out["sweep"][sig] = {"eff_rank_mean": float(np.mean(ers))}
    return out


def main():
    out = {}
    print("noise injection ...", flush=True)
    out["noise_injection_on_docking"] = noise_injection()

    # ---- ChEMBL re-fetch with metadata ----
    print("fetching ChEMBL with metadata ...", flush=True)
    tm = json.load(open(OUTD / "chembl_groundtruth_summary.json"))["target_meta"]
    recs = []
    for pdb, v in tm.items():
        for tid in v.get("chembl_targets", [])[:2]:
            for s, pc, st, at, org in fetch_with_meta(tid):
                k = ik(s)
                if k: recs.append((k, pdb, pc, st, at, org))
        print(f"  {pdb}: cumulative {len(recs)}", flush=True)
    long = pd.DataFrame(recs, columns=["inchikey", "pdb", "pchembl", "standard_type", "assay_type", "target_organism"])
    # max pchembl per (inchikey, pdb, type-grouping) handled by pivot median later
    long.to_csv(OUTD / "chembl_affinity_meta_long.csv", index=False)
    out["n_records"] = int(len(long))
    out["type_counts"] = long.standard_type.value_counts().to_dict()
    out["organism_top"] = long.target_organism.value_counts().head(5).to_dict()

    out["blocks"] = {
        "all_types": build_block(long),
        "Ki_Kd_binding": build_block(long, types=["Ki", "Kd"], assay=["B"]),
        "IC50_EC50": build_block(long, types=["IC50", "EC50"]),
        "human_only": build_block(long, organism="Homo sapiens"),
        "Ki_Kd_human_binding": build_block(long, types=["Ki", "Kd"], organism="Homo sapiens", assay=["B"]),
    }
    (OUTD / "review_assay_heterogeneity_summary.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
