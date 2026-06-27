"""
Reviewer #1 (geometric validation): redock each panel target's co-crystal ligand and
measure RMSD to the crystallographic pose. Pipeline per target:
  1. download the PDB from RCSB
  2. extract the orthosteric ligand (largest drug-like HETATM nearest the docking box)
  3. prepare it (obabel, pH 7.4, Gasteiger) -> pdbqt
  4. redock with AutoDock Vina into the prepared receptor, using the recovered box
  5. RMSD (symmetry-aware, obrms) of the top-scored pose vs the native ligand
Success = RMSD < 2.0 A (standard redocking criterion).
"""
import os, sys, subprocess, json, urllib.request
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(os.environ.get("DOCKING_RMT_ROOT") or Path(__file__).resolve().parents[2])
OUTD = ROOT / "negative_results_paper/analysis"
REC = ROOT / "toxicodynamics/data/receptors"
TMP = Path(os.environ.get("REPRO_TMPDIR", "/tmp")) / "tmp" / "redock"
TMP.mkdir(parents=True, exist_ok=True)
OBABEL = str(Path.home() / "Library/Python/3.13/bin/obabel")
VINA = "/opt/homebrew/bin/vina"
OBRMS = "/opt/homebrew/bin/obrms"

# not-a-ligand HETATM codes (water, ions, common crystallization additives, sugars, lipids)
SKIP = {"HOH", "DOD", "SO4", "PO4", "PEG", "GOL", "EDO", "ACT", "NAG", "MAN", "BMA", "FUC",
        "CL", "NA", "K", "ZN", "MG", "CA", "MN", "FE", "CU", "NI", "CD", "HG", "IOD", "BR",
        "DMS", "TRS", "EPE", "MES", "FMT", "BME", "PG4", "1PE", "P6G", "PEG", "PGE", "OLC",
        "OLA", "CLR", "PLM", "Y01", "HEM", "FLC", "CIT", "TLA", "MPD", "BOG", "LMT", "DMU",
        "ACE", "NH2", "SIN", "ACY", "EOH", "IPA", "URE", "GAI", "NO3", "AZI", "PO3"}


def run(cmd, **kw):
    return subprocess.run(cmd, capture_output=True, text=True, timeout=kw.get("t", 600))


def extract_ligand(pdb_path, box_center):
    """return (resname, list-of-HETATM-lines) for the drug-like ligand nearest the box."""
    cands = {}
    for ln in open(pdb_path):
        if ln.startswith("HETATM"):
            res = ln[17:20].strip()
            if res in SKIP:
                continue
            chain = ln[21]; seq = ln[22:26].strip()
            key = (res, chain, seq)
            try:
                xyz = [float(ln[30:38]), float(ln[38:46]), float(ln[46:54])]
            except ValueError:
                continue
            cands.setdefault(key, []).append((ln, xyz))
    if not cands:
        return None, None
    best, bestscore = None, -1e9
    for key, atoms in cands.items():
        if len(atoms) < 10:           # drug-like size
            continue
        cen = np.mean([a[1] for a in atoms], 0)
        d = np.linalg.norm(cen - box_center)
        score = len(atoms) - 3 * d     # prefer big and near-box
        if score > bestscore:
            bestscore, best = score, key
    if best is None:
        return None, None
    return best[0], [a[0] for a in cands[best]]


def redock(pdb, box):
    """Self-contained from RCSB: receptor + ligand + box all in the crystal frame,
    so RMSD is meaningful regardless of the source study's receptor preparation."""
    d = TMP / pdb; d.mkdir(exist_ok=True)
    raw = d / f"{pdb}.pdb"
    if not raw.exists():
        try:
            urllib.request.urlretrieve(f"https://files.rcsb.org/download/{pdb.upper()}.pdb", raw)
        except Exception as e:
            return {"pdb": pdb, "status": f"download_failed:{e}"}
    center = np.array([box.center_x, box.center_y, box.center_z])
    resname, lines = extract_ligand(raw, center)
    if resname is None:
        return {"pdb": pdb, "status": "no_druglike_ligand"}
    native = d / "native.pdb"
    native.write_text("".join(lines) + "END\n")
    lig_centroid = np.mean([[float(l[30:38]), float(l[38:46]), float(l[46:54])] for l in lines], 0)
    # protein-only receptor from the SAME crystal frame (drop HETATM/water, altloc B)
    prot = d / "protein.pdb"
    with open(prot, "w") as fo:
        for ln in open(raw):
            if ln.startswith("ATOM") and ln[16] in (" ", "A"):
                fo.write(ln)
        fo.write("END\n")
    rec = d / "receptor.pdbqt"
    run([OBABEL, str(prot), "-O", str(rec), "-xr", "-p", "7.4"], t=300)
    if not rec.exists() or rec.stat().st_size == 0:
        return {"pdb": pdb, "status": "receptor_prep_failed", "ligand": resname}
    # prepare ligand -> pdbqt and a heavy-atom sdf reference
    ligqt = d / "lig.pdbqt"; nat_sdf = d / "native.sdf"
    run([OBABEL, str(native), "-O", str(ligqt), "-p", "7.4", "--partialcharge", "gasteiger"])
    run([OBABEL, str(native), "-O", str(nat_sdf), "-d"])   # heavy-atom reference
    if not ligqt.exists() or ligqt.stat().st_size == 0:
        return {"pdb": pdb, "status": "ligand_prep_failed", "ligand": resname}
    box = type("B", (), {"center_x": lig_centroid[0], "center_y": lig_centroid[1], "center_z": lig_centroid[2]})()
    out = d / "docked.pdbqt"
    vr = run([VINA, "--receptor", str(rec), "--ligand", str(ligqt),
              "--center_x", str(box.center_x), "--center_y", str(box.center_y), "--center_z", str(box.center_z),
              "--size_x", "22", "--size_y", "22", "--size_z", "22",
              "--exhaustiveness", "16", "--num_modes", "5", "--out", str(out)], t=900)
    if not out.exists() or out.stat().st_size == 0:
        return {"pdb": pdb, "status": "dock_failed", "ligand": resname, "err": vr.stderr[-200:]}
    # top pose -> heavy-atom sdf
    top = d / "top.pdbqt"; run([VINA + "_split", "--input", str(out)])  # may create _ligand_1.pdbqt
    splitfile = out.with_name("docked_ligand_1.pdbqt")
    pose_src = splitfile if splitfile.exists() else out
    top_sdf = d / "top.sdf"
    run([OBABEL, str(pose_src), "-O", str(top_sdf), "-d", "-f", "1", "-l", "1"])
    rr = run([OBRMS, str(nat_sdf), str(top_sdf)])
    rmsd = None
    for tok in rr.stdout.replace("\n", " ").split():
        try:
            rmsd = float(tok)
        except ValueError:
            pass
    # vina top affinity
    aff = None
    for ln in open(out):
        if ln.startswith("REMARK VINA RESULT"):
            aff = float(ln.split()[3]); break
    return {"pdb": pdb, "status": "ok", "ligand": resname, "rmsd": rmsd,
            "vina_affinity": aff}


def main():
    boxes = pd.read_csv(OUTD / "docking_boxes.csv").set_index("pdb")
    targets = sys.argv[1:] if len(sys.argv) > 1 else list(boxes.index)
    results = []
    for pdb in targets:
        if pdb not in boxes.index:
            continue
        try:
            r = redock(pdb, boxes.loc[pdb])
        except Exception as e:
            r = {"pdb": pdb, "status": f"error:{e}"}
        results.append(r)
        print(f"{pdb}: {r.get('status')} ligand={r.get('ligand')} rmsd={r.get('rmsd')}", flush=True)
    ok = [r for r in results if r["status"] == "ok" and r.get("rmsd") is not None]
    rmsds = [r["rmsd"] for r in ok]
    summ = {"n_attempted": len(results), "n_redocked": len(ok),
            "median_rmsd": float(np.median(rmsds)) if rmsds else None,
            "frac_rmsd_below_2A": float(np.mean([x < 2.0 for x in rmsds])) if rmsds else None,
            "frac_rmsd_below_3A": float(np.mean([x < 3.0 for x in rmsds])) if rmsds else None,
            "results": results}
    (OUTD / "redock_validation_summary.json").write_text(json.dumps(summ, indent=2))
    print(json.dumps({k: summ[k] for k in list(summ)[:5]}, indent=2))


if __name__ == "__main__":
    main()
