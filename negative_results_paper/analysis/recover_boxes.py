"""
Phase C prerequisite: recover docking grid-box centers/sizes for each target by
reconstructing the pocket from the SAME residues used in the original docking.
The residue_matrices column names (e.g. 5va1_met554) define the pocket residues;
we take their atom coordinates from {pdb}_clean.pdbqt -> centroid = box center,
bounding box + padding = box size. Output: docking_boxes.csv.
"""
import re, json
import os
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(os.environ.get("DOCKING_RMT_ROOT") or Path(__file__).resolve().parents[2])
RESD = ROOT / "residue_matrices"
RECD = ROOT / "toxicodynamics/data/receptors"
OUTD = ROOT / "negative_results_paper/analysis"
PAD = 8.0; MAXSIZE = 30.0; MINSIZE = 18.0


def parse_pocket_residues(cols):
    """from columns like '5va1_met554' -> set of (RESNAME_UPPER, resseq_int)."""
    out = set()
    for c in cols:
        m = re.match(r".+?_([a-zA-Z]+)(\d+)$", c)
        if m:
            out.add((m.group(1).upper(), int(m.group(2))))
    return out


def read_pdbqt_atoms(path):
    """return list of (resname, resseq, x, y, z) from ATOM/HETATM records."""
    rows = []
    for line in open(path):
        if line.startswith(("ATOM", "HETATM")):
            try:
                resname = line[17:20].strip().upper()
                resseq = int(line[22:26])
                x = float(line[30:38]); y = float(line[38:46]); z = float(line[46:54])
                rows.append((resname, resseq, x, y, z))
            except Exception:
                continue
    return rows


def main():
    rows = []
    for f in sorted(RESD.glob("*_residue_matrix.csv")):
        pdb = f.name.split("_residue_matrix")[0]
        # map V1A panel col -> 9uwl residue file naming is already 9fzj etc.; receptor file:
        rec = RECD / f"{pdb}_clean.pdbqt"
        if not rec.exists():
            # V1A homology / alt names
            alt = {"V1A": "V1A", "9uwl": "V1A"}.get(pdb)
            rec = RECD / f"{alt}_clean.pdbqt" if alt else rec
        cols = pd.read_csv(f, nrows=0).columns.drop("ligand_id", errors="ignore")
        pocket = parse_pocket_residues(cols)
        if not rec.exists() or not pocket:
            rows.append({"pdb": pdb, "status": f"missing receptor={not rec.exists()} pocket={len(pocket)}"})
            print(f"{pdb}: SKIP (receptor exists={rec.exists()}, pocket res={len(pocket)})", flush=True)
            continue
        atoms = read_pdbqt_atoms(rec)
        adf = pd.DataFrame(atoms, columns=["rn", "rs", "x", "y", "z"])
        sel = adf.merge(pd.DataFrame(list(pocket), columns=["rn", "rs"]), on=["rn", "rs"], how="inner")
        if len(sel) < 5:
            # fall back: match by resseq only (resname mismatch from protonation/naming)
            sel = adf[adf["rs"].isin([rs for _, rs in pocket])]
        coords = sel[["x", "y", "z"]].values
        if len(coords) < 5:
            rows.append({"pdb": pdb, "status": f"too few pocket atoms ({len(coords)})"})
            print(f"{pdb}: too few atoms ({len(coords)})", flush=True); continue
        center = coords.mean(0)
        size = np.clip((coords.max(0) - coords.min(0)) + PAD, MINSIZE, MAXSIZE)
        rows.append({"pdb": pdb, "status": "ok",
                     "n_pocket_res": len(pocket), "n_pocket_atoms": int(len(coords)),
                     "center_x": round(float(center[0]), 3), "center_y": round(float(center[1]), 3),
                     "center_z": round(float(center[2]), 3),
                     "size_x": round(float(size[0]), 1), "size_y": round(float(size[1]), 1),
                     "size_z": round(float(size[2]), 1)})
        print(f"{pdb}: center=({center[0]:.1f},{center[1]:.1f},{center[2]:.1f}) "
              f"size=({size[0]:.0f},{size[1]:.0f},{size[2]:.0f}) from {len(coords)} atoms", flush=True)

    out = pd.DataFrame(rows)
    out.to_csv(OUTD / "docking_boxes.csv", index=False)
    ok = (out["status"] == "ok").sum()
    print(f"\nRECOVERED {ok}/{len(out)} boxes -> docking_boxes.csv")
    (OUTD / "docking_boxes_summary.json").write_text(json.dumps(
        {"n_total": int(len(out)), "n_ok": int(ok),
         "failed": out[out["status"] != "ok"][["pdb", "status"]].to_dict("records")}, indent=2))


if __name__ == "__main__":
    main()
