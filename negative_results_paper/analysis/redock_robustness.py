"""
Reviewer #1, robustness arm: is the redocked pose stable to grid-box and protonation
choices? For a few well-behaved targets we re-dock under (a) a +3 A box-center shift,
(b) a larger 28 A box, and (c) ligand protonation at pH 6.5 and 8.0, and report RMSD to
the crystal pose for each. Stable low RMSD => the geometric result is not knife-edge.
"""
import os, subprocess, json
from pathlib import Path
import numpy as np

ROOT = Path(os.environ.get("DOCKING_RMT_ROOT") or Path(__file__).resolve().parents[2])
OUTD = ROOT / "negative_results_paper/analysis"
TMP = Path(os.environ.get("REPRO_TMPDIR", "/tmp")) / "tmp" / "redock"
OBABEL = str(Path.home() / "Library/Python/3.13/bin/obabel")
VINA = "/opt/homebrew/bin/vina"; OBRMS = "/opt/homebrew/bin/obrms"
TARGETS = ["1m2z", "4ey7", "2rh1", "2ydo"]   # cached, well-redocking


def run(c, t=900): return subprocess.run(c, capture_output=True, text=True, timeout=t)


def centroid(pdb):
    xs = [[float(l[30:38]), float(l[38:46]), float(l[46:54])] for l in open(pdb) if l.startswith(("ATOM", "HETATM"))]
    return np.mean(xs, 0)


def dock_rmsd(rec, ligqt, nat_sdf, cx, cy, cz, size, tag, d):
    out = d / f"dock_{tag}.pdbqt"
    run([VINA, "--receptor", str(rec), "--ligand", str(ligqt),
         "--center_x", str(cx), "--center_y", str(cy), "--center_z", str(cz),
         "--size_x", str(size), "--size_y", str(size), "--size_z", str(size),
         "--exhaustiveness", "16", "--num_modes", "3", "--out", str(out)])
    if not out.exists() or out.stat().st_size == 0:
        return None
    sdf = d / f"dock_{tag}.sdf"
    run([OBABEL, str(out), "-O", str(sdf), "-d", "-f", "1", "-l", "1"])
    rr = run([OBRMS, str(nat_sdf), str(sdf)])
    val = None
    for tok in rr.stdout.split():
        try: val = float(tok)
        except ValueError: pass
    return val


def main():
    res = {}
    for pdb in TARGETS:
        d = TMP / pdb
        rec, native, nat_sdf = d / "receptor.pdbqt", d / "native.pdb", d / "native.sdf"
        if not (rec.exists() and native.exists()):
            res[pdb] = {"status": "not_cached"}; continue
        c = centroid(native)
        variants = {}
        # baseline 22
        variants["base_22A"] = dock_rmsd(rec, d / "lig.pdbqt", nat_sdf, c[0], c[1], c[2], 22, "base", d)
        # +3A center shift
        variants["shift_+3A"] = dock_rmsd(rec, d / "lig.pdbqt", nat_sdf, c[0] + 3, c[1], c[2], 22, "shift", d)
        # larger box 28
        variants["box_28A"] = dock_rmsd(rec, d / "lig.pdbqt", nat_sdf, c[0], c[1], c[2], 28, "big", d)
        # protonation pH 6.5 and 8.0
        for ph in [6.5, 8.0]:
            lq = d / f"lig_ph{ph}.pdbqt"
            run([OBABEL, str(native), "-O", str(lq), "-p", str(ph), "--partialcharge", "gasteiger"])
            variants[f"pH_{ph}"] = dock_rmsd(rec, lq, nat_sdf, c[0], c[1], c[2], 22, f"ph{ph}", d)
        res[pdb] = {k: (round(v, 2) if v is not None else None) for k, v in variants.items()}
        print(pdb, res[pdb], flush=True)
    allv = [v for r in res.values() for v in r.values() if isinstance(v, float)]
    out = {"per_target": res, "all_variants_below_2A": float(np.mean([x < 2 for x in allv])) if allv else None,
           "max_rmsd_any_variant": float(np.max(allv)) if allv else None}
    (OUTD / "redock_robustness_summary.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
