"""
Phase C (strong): docking-quality invariance with a GENUINELY DIFFERENT scoring
function. smina 'ad4_scoring' = AutoDock4 force field (12-6 LJ + 12-10 H-bond +
ad4 desolvation + electrostatics), a different functional form AND different scale
from Vina's empirical (Gaussian steric + hydrophobic + H-bond). Re-dock the SAME
prepped ligands/boxes used for Vina, then compare panels: if AD4 still gives a
rank-2 panel whose PC1 aligns with Vina's, the collapse is scoring-physics-invariant.
"""
import os, subprocess, time, json
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(os.environ.get("DOCKING_RMT_ROOT") or Path(__file__).resolve().parents[2])
OUTD = ROOT / "negative_results_paper/analysis"
RECD = ROOT / "toxicodynamics/data/receptors"
SMINA = str(Path.home() / "miniconda3/envs/dock/bin/smina")
WORK = Path(os.environ.get("REPRO_TMPDIR", "/tmp")) / "tmp" / "redock"   # same ligands as Vina job
TARGETS = ['5va1', '4ey7', '6cm4', '5u09', '1m2z', '6lqa']
EXHAUST = 8


def smina_ad4(receptor, ligand, box, outp):
    cmd = [SMINA, "--receptor", str(receptor), "--ligand", str(ligand),
           "--center_x", str(box[0]), "--center_y", str(box[1]), "--center_z", str(box[2]),
           "--size_x", str(box[3]), "--size_y", str(box[4]), "--size_z", str(box[5]),
           "--scoring", "ad4_scoring", "--exhaustiveness", str(EXHAUST), "--num_modes", "1",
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


def main():
    boxes = pd.read_csv(OUTD / "docking_boxes.csv").set_index("pdb")
    ligfiles = sorted(WORK.glob("lig_*.pdbqt"))
    ligids = [int(p.stem.split("_")[1]) for p in ligfiles]
    print(f"{len(ligfiles)} ligands x {len(TARGETS)} targets (smina ad4_scoring)", flush=True)
    recs = []; t0 = time.time(); csvp = OUTD / "ad4_scores.csv"
    for ti, tgt in enumerate(TARGETS):
        b = boxes.loc[tgt]; box = [b.center_x, b.center_y, b.center_z, b.size_x, b.size_y, b.size_z]
        rec = RECD / f"{tgt}_clean.pdbqt"
        for lp, lid in zip(ligfiles, ligids):
            s = smina_ad4(rec, lp, box, WORK / f"ad4_{lid}_{tgt}.pdbqt")
            recs.append({"ligand_id": lid, "target": tgt, "ad4": s})
            pd.DataFrame(recs).to_csv(csvp, index=False)
        print(f"[{ti+1}/{len(TARGETS)}] {tgt} done, {(time.time()-t0)/60:.1f} min", flush=True)

    ad4 = pd.DataFrame(recs)
    # ---- combine with Vina/Vinardo + original, compute cross-scoring invariance ----
    out = {"n_runs": int(len(ad4)), "targets": TARGETS, "scoring_compared": ["vina", "vinardo", "ad4", "orig_vina"]}
    rd = OUTD / "redock_scores.csv"
    if rd.exists():
        v = pd.read_csv(rd)
        m = v.merge(ad4, on=["ligand_id", "target"], how="inner")
        def panel(col):
            return m.pivot_table(index="ligand_id", columns="target", values=col).dropna(axis=0, how="any")
        cols = ["vina", "vinardo", "ad4", "orig_vina"]
        panels = {c: panel(c) for c in cols if c in m.columns}
        common = None
        for P in panels.values():
            common = P.index if common is None else common.intersection(P.index)
        out["n_common_ligands"] = int(len(common))
        if len(common) >= 8:
            pc1 = {};
            for c, P in panels.items():
                P = P.loc[common]
                Z = (P - P.mean(0)) / (P.std(0, ddof=1) + 1e-9)
                C = (Z.values.T @ Z.values) / (len(P) - 1)
                ev, evec = np.linalg.eigh(C)
                out[f"eff_rank_{c}"] = float(ev.sum()**2 / (ev**2).sum())
                out[f"pc1_frac_{c}"] = float(ev[-1] / ev.sum())
                pc1[c] = Z.values @ evec[:, -1]
            # cross-scoring PC1 agreement + per-target corr (vina vs ad4)
            out["PC1_abscorr"] = {f"{a}_vs_{b}": float(abs(np.corrcoef(pc1[a], pc1[b])[0, 1]))
                                  for i, a in enumerate(pc1) for b in list(pc1)[i+1:]}
            Pv = panels["vina"].loc[common]; Pa = panels["ad4"].loc[common]
            out["per_target_vina_vs_ad4_corr"] = {t: float(np.corrcoef(Pv[t], Pa[t])[0, 1]) for t in Pv.columns}
    (OUTD / "rescore_ad4_summary.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
