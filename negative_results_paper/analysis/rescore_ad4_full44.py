"""
Phase C (FULL 44-panel, strong): docking-quality invariance with a genuinely
different scoring function over the WHOLE panel.
We already have all 44 Vina scores for every compound (df_final). So we only run
the DIFFERENT scoring -- smina ad4_scoring (AutoDock4 force field) -- on a compound
sample x all 44 targets, then ask whether the AD4 44-panel reproduces the Vina
44-panel: per-target rho(Vina, AD4) for all 44, the AD4 panel effective rank & PC1,
and PC1(Vina) vs PC1(AD4). Writes incrementally.
"""
import os, subprocess, time, json
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(os.environ.get("DOCKING_RMT_ROOT") or Path(__file__).resolve().parents[2])
OUTD = ROOT / "negative_results_paper/analysis"
RECD = ROOT / "toxicodynamics/data/receptors"
SMINA = str(Path.home() / "miniconda3/envs/dock/bin/smina")
OBABEL = str(Path.home() / "Library/Python/3.13/bin/obabel")
WORK = Path(os.environ.get("REPRO_TMPDIR", "/tmp")) / "tmp" / "ad4full"
WORK.mkdir(parents=True, exist_ok=True)
N_LIG = 48
EXHAUST = 8


def prep(smi, p):
    if p.exists() and p.stat().st_size > 0:
        return True
    subprocess.run([OBABEL, f"-:{smi}", "-O", str(p), "--gen3d", "--partialcharge", "gasteiger"],
                   capture_output=True, text=True, timeout=120)
    return p.exists() and p.stat().st_size > 0


def ad4(receptor, ligand, box, outp):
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
    boxes = pd.read_csv(OUTD / "docking_boxes.csv")
    boxes = boxes[boxes["status"] == "ok"].set_index("pdb")
    hdr = pd.read_csv(ROOT / "df_final_v4.csv", nrows=0).columns
    TARGETS = [t for t in boxes.index if t in hdr]   # drops 9uwl (=V1A, named differently)
    print(f"targets with boxes & df column: {len(TARGETS)}", flush=True)

    df = pd.read_csv(ROOT / "df_final_v4.csv", usecols=['ligand_id', 'Cleaned SMILES',
                     'Butina_clusters', 'MW, g/mol'] + TARGETS).dropna(subset=['Cleaned SMILES'])
    # diverse sample: distinct Butina clusters, spanning MW
    samp = df.drop_duplicates('Butina_clusters').sample(min(N_LIG, df['Butina_clusters'].nunique()),
                                                        random_state=1).reset_index(drop=True)
    print(f"sample {len(samp)} ligands x {len(TARGETS)} targets (smina ad4)", flush=True)

    ligpaths = {}
    for _, r in samp.iterrows():
        p = WORK / f"lig_{r['ligand_id']}.pdbqt"
        if prep(r['Cleaned SMILES'], p):
            ligpaths[int(r['ligand_id'])] = p
    print(f"prepped {len(ligpaths)} ligands", flush=True)

    recs = []; t0 = time.time(); csvp = OUTD / "ad4_full44_scores.csv"
    for ti, tgt in enumerate(TARGETS):
        b = boxes.loc[tgt]; box = [b.center_x, b.center_y, b.center_z, b.size_x, b.size_y, b.size_z]
        rec = RECD / f"{tgt}_clean.pdbqt"
        if not rec.exists():
            continue
        for lid, lp in ligpaths.items():
            s = ad4(rec, lp, box, WORK / f"o_{lid}_{tgt}.pdbqt")
            recs.append({"ligand_id": lid, "target": tgt, "ad4": s})
        pd.DataFrame(recs).to_csv(csvp, index=False)
        print(f"[{ti+1}/{len(TARGETS)}] {tgt} {(time.time()-t0)/60:.1f}min", flush=True)

    A = pd.DataFrame(recs)
    Aw = A.pivot_table(index="ligand_id", columns="target", values="ad4")
    # Vina 44-panel for the SAME ligands from df_final
    Vw = df.set_index('ligand_id').loc[Aw.index, TARGETS].clip(upper=0)
    common_t = [t for t in TARGETS if t in Aw.columns and Aw[t].notna().sum() >= 10]
    Aw = Aw[common_t].dropna(axis=0, how='any'); Vw = Vw.loc[Aw.index, common_t]

    def effrank_pc1(M):
        Z = (M - M.mean(0)) / (M.std(0, ddof=1) + 1e-9)
        C = (Z.values.T @ Z.values) / (len(M) - 1)
        ev, evec = np.linalg.eigh(C)
        return float(ev.sum()**2 / (ev**2).sum()), float(ev[-1] / ev.sum()), Z.values @ evec[:, -1]

    out = {"n_targets_docked": len(common_t), "n_ligands": int(len(Aw)), "exhaustiveness": EXHAUST}
    if len(Aw) >= 12 and len(common_t) >= 20:
        er_a, pc1_a, sa = effrank_pc1(Aw)
        er_v, pc1_v, sv = effrank_pc1(Vw)
        out["eff_rank_AD4_panel"] = er_a; out["pc1_frac_AD4"] = pc1_a
        out["eff_rank_Vina_panel"] = er_v; out["pc1_frac_Vina"] = pc1_v
        out["PC1_Vina_vs_AD4_abscorr"] = float(abs(np.corrcoef(sv, sa)[0, 1]))
        pt = {t: float(np.corrcoef(Vw[t], Aw[t])[0, 1]) for t in common_t}
        out["per_target_Vina_AD4_corr"] = pt
        out["per_target_corr_median"] = float(np.median(list(pt.values())))
        out["per_target_corr_min"] = float(np.min(list(pt.values())))
    (OUTD / "rescore_ad4_full44_summary.json").write_text(json.dumps(out, indent=2))
    print(json.dumps({k: v for k, v in out.items() if k != "per_target_Vina_AD4_corr"}, indent=2))


if __name__ == "__main__":
    main()
