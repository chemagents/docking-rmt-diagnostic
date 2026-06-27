"""
Decoy-enrichment benchmark, part 2: dock actives + decoys into the SAME RCSB-prepared
receptor (reused from the redocking validation) with one consistent Vina setup, so
scores are comparable. Writes one score table per target (resumable).
"""
import os, sys, subprocess
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(os.environ.get("DOCKING_RMT_ROOT") or Path(__file__).resolve().parents[2])
OUTD = ROOT / "negative_results_paper/analysis"
SET = OUTD / "decoy_sets"
SCO = OUTD / "decoy_scores"; SCO.mkdir(exist_ok=True)
REC_DIR = ROOT / "toxicodynamics/data/receptors"          # source panel receptors (the studied protocol)
BOXES = pd.read_csv(OUTD / "docking_boxes.csv").set_index("pdb")
WORK = Path(os.environ.get("REPRO_TMPDIR", "/tmp")) / "tmp" / "decoydock"; WORK.mkdir(parents=True, exist_ok=True)
OBABEL = str(Path.home() / "Library/Python/3.13/bin/obabel")
VINA = "/opt/homebrew/bin/vina"


def run(c, t=300):
    try: return subprocess.run(c, capture_output=True, text=True, timeout=t)
    except Exception: return None


def centroid(pdb):
    xs = [[float(l[30:38]), float(l[38:46]), float(l[46:54])]
          for l in open(pdb) if l.startswith(("ATOM", "HETATM"))]
    return np.mean(xs, 0)


def dock_one(smi, rec, c, sz, d, tag):
    lig = d / f"{tag}.pdbqt"
    if not lig.exists():
        run([OBABEL, f"-:{smi}", "-O", str(lig), "--gen3d", "-p", "7.4", "--partialcharge", "gasteiger"], t=120)
    if not lig.exists() or lig.stat().st_size == 0:
        return None
    out = d / f"{tag}_out.pdbqt"
    run([VINA, "--receptor", str(rec), "--ligand", str(lig),
         "--center_x", str(c[0]), "--center_y", str(c[1]), "--center_z", str(c[2]),
         "--size_x", str(sz), "--size_y", str(sz), "--size_z", str(sz),
         "--cpu", "2", "--exhaustiveness", "8", "--num_modes", "1", "--out", str(out)], t=300)
    if not out.exists() or out.stat().st_size == 0:
        return None
    for ln in open(out):
        if ln.startswith("REMARK VINA RESULT"):
            return float(ln.split()[3])
    return None


def main():
    targets = sys.argv[1:] if len(sys.argv) > 1 else [p.stem for p in SET.glob("*.csv")]
    for pdb in targets:
        scofile = SCO / f"{pdb}.csv"
        rec = REC_DIR / f"{pdb}_clean.pdbqt"
        if not rec.exists() or pdb not in BOXES.index:
            print(f"{pdb}: no source receptor/box, skip", flush=True); continue
        b = BOXES.loc[pdb]; c = (float(b.center_x), float(b.center_y), float(b.center_z))
        sz = min(float(b.size_x), 24.0)
        lig = pd.read_csv(SET / f"{pdb}.csv")
        done = {}
        if scofile.exists():
            done = dict(pd.read_csv(scofile)[['id', 'dock']].values)
        d = WORK / pdb; d.mkdir(exist_ok=True)
        rows = []
        for _, r in lig.iterrows():
            if r['id'] in done and not pd.isna(done[r['id']]):
                rows.append({"id": r['id'], "label": r['label'], "dock": done[r['id']]}); continue
            sc = dock_one(r['smiles'], rec, c, sz, d, r['id'])
            rows.append({"id": r['id'], "label": r['label'], "dock": sc})
            pd.DataFrame(rows).to_csv(scofile, index=False)   # incremental save
        n_ok = sum(1 for x in rows if x['dock'] is not None)
        print(f"{pdb}: docked {n_ok}/{len(rows)}", flush=True)
    print("DONE")


if __name__ == "__main__":
    main()
