"""
Phase D (strong): is the low-rank collapse a docking artifact, or intrinsic to
target-panel representations? Build an EXPERIMENTAL affinity fingerprint over the
SAME 44 antitargets -- real ChEMBL pChEMBL binding affinities on drug-rich chemistry
(not docking, not our non-drug set) -- and apply the identical RMT effective-rank
diagnostic. If it is ALSO low-rank, the collapse is intrinsic, not a docking/
non-drug-chemistry artifact.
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


def fetch_target_activities(tid, max_pages=40):
    rows = []
    url = (f"{BASE}/activity.json?target_chembl_id={tid}&pchembl_value__isnull=false"
           f"&standard_type__in=IC50,Ki,Kd,EC50&limit=1000&only=canonical_smiles,pchembl_value")
    for _ in range(max_pages):
        try:
            j = requests.get(url, timeout=60).json()
        except Exception as e:
            print("  err", tid, e, flush=True); break
        for a in j.get("activities", []):
            s = a.get("canonical_smiles"); pc = a.get("pchembl_value")
            if s and pc is not None:
                rows.append((s, float(pc)))
        nxt = j.get("page_meta", {}).get("next")
        if not nxt: break
        url = "https://www.ebi.ac.uk" + nxt; time.sleep(0.15)
    return rows


def ik(s):
    m = Chem.MolFromSmiles(str(s)); return Chem.MolToInchiKey(m) if m else None


def eff_rank_pc1(C):
    ev = np.linalg.eigvalsh(C); ev = np.clip(ev, 0, None)[::-1]
    tot = ev.sum()
    return float(tot**2 / (ev**2).sum()), float(ev[0] / tot)


def main():
    tm = json.load(open(OUTD / "chembl_groundtruth_summary.json"))["target_meta"]
    # long table: inchikey, pdb, max pchembl
    recs = {}
    meta = {}
    for pdb, v in tm.items():
        tids = v.get("chembl_targets", [])
        if not tids: continue
        rows = []
        for tid in tids[:2]:
            rows += fetch_target_activities(tid)
        # max pchembl per inchikey
        best = {}
        for s, pc in rows:
            k = ik(s)
            if k: best[k] = max(best.get(k, 0), pc)
        for k, pc in best.items():
            recs[(k, pdb)] = pc
        meta[pdb] = {"gene": v["gene"], "n_measured_compounds": len(best)}
        print(f"{pdb} {v['gene']}: {len(best)} measured compounds", flush=True)

    long = pd.DataFrame([(k[0], k[1], pc) for k, pc in recs.items()],
                        columns=["inchikey", "pdb", "pchembl"])
    M = long.pivot_table(index="inchikey", columns="pdb", values="pchembl")
    out = {"n_targets": int(M.shape[1]), "n_compounds_total": int(M.shape[0])}

    # compounds measured against >= K targets (broadly-profiled, drug-rich)
    for K in [4, 6, 8]:
        sub = M[M.notna().sum(1) >= K]
        out[f"n_compounds_ge{K}_targets"] = int(len(sub))

    # primary: pairwise-complete correlation over compounds tested vs each target PAIR
    sub = M[M.notna().sum(1) >= 4]
    C = sub.corr(min_periods=20).values           # pairwise-complete Pearson
    keep = ~np.isnan(C).all(0)
    C = C[np.ix_(keep, keep)]
    C = np.nan_to_num(C, nan=0.0); np.fill_diagonal(C, 1.0)
    er, pc1 = eff_rank_pc1(C)
    iu = np.triu_indices(C.shape[0], 1)
    out["pairwise_complete"] = {
        "n_targets_used": int(C.shape[0]), "n_compounds": int(len(sub)),
        "eff_rank": er, "pc1_frac": pc1,
        "mean_abs_offdiag_corr": float(np.nanmean(np.abs(C[iu]))),
        "median_abs_offdiag_corr": float(np.nanmedian(np.abs(C[iu]))),
    }
    # secondary: dense sub-block (floor-impute untested as pChEMBL 4 ~ inactive)
    dense = M[M.notna().sum(1) >= 8].copy()
    if len(dense) >= 30:
        D = dense.fillna(4.0).values
        D = D[:, dense.notna().sum(0).values >= 30]   # targets with enough data
        Z = (D - D.mean(0)) / (D.std(0, ddof=1) + 1e-9)
        Cc = (Z.T @ Z) / (len(D) - 1)
        er2, pc2 = eff_rank_pc1(Cc)
        out["dense_floor_imputed"] = {"n_compounds": int(len(dense)), "n_targets": int(D.shape[1]),
                                      "eff_rank": er2, "pc1_frac": pc2}
    out["comparison"] = {"our_docking_panel_eff_rank": 2.0, "interpretation":
        "If experimental affinity fingerprint on the same 44 antitargets is also low-rank, "
        "the collapse is intrinsic to target-panel representations, not a docking/non-drug artifact."}
    out["target_meta"] = meta
    long.to_csv(OUTD / "chembl_affinity_long.csv", index=False)
    (OUTD / "chembl_affinity_fingerprint_summary.json").write_text(json.dumps(out, indent=2))
    print(json.dumps({k: v for k, v in out.items() if k not in ("target_meta",)}, indent=2))


if __name__ == "__main__":
    main()
