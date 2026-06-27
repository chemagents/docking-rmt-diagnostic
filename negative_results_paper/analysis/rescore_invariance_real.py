"""
Phase C (real): docking-quality invariance via re-docking with TWO scoring functions.
Re-dock a diverse compound sample x representative targets with AutoDock Vina using
the 'vina' and 'vinardo' scoring functions (boxes recovered from pocket residues).
If the two scoring functions give near-identical panels (high per-target correlation,
PC1s aligned, same low effective rank), the low-rank collapse is scoring-invariant.
Writes incrementally so partial results survive interruption.
"""
import os, subprocess, tempfile, time, json
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(os.environ.get("DOCKING_RMT_ROOT") or Path(__file__).resolve().parents[2])
OUTD = ROOT / "negative_results_paper/analysis"
RECD = ROOT / "toxicodynamics/data/receptors"
VINA = "/opt/homebrew/bin/vina"
OBABEL = str(Path.home() / "Library/Python/3.13/bin/obabel")
WORK = Path(os.environ.get("REPRO_TMPDIR", "/tmp")) / "tmp" / "redock"
WORK.mkdir(parents=True, exist_ok=True)

TARGETS = ['5va1', '4ey7', '6cm4', '5u09', '1m2z', '6lqa']  # diverse pockets
N_LIG = 24
EXHAUST = 8
SCORINGS = ['vina', 'vinardo']


def prep_ligand(smi, path):
    r = subprocess.run([OBABEL, f"-:{smi}", "-O", str(path), "--gen3d", "--partialcharge", "gasteiger"],
                       capture_output=True, text=True, timeout=120)
    return path.exists() and path.stat().st_size > 0


def dock(receptor, ligand, box, scoring, outp):
    cmd = [VINA, "--receptor", str(receptor), "--ligand", str(ligand),
           "--center_x", str(box[0]), "--center_y", str(box[1]), "--center_z", str(box[2]),
           "--size_x", str(box[3]), "--size_y", str(box[4]), "--size_z", str(box[5]),
           "--scoring", scoring, "--exhaustiveness", str(EXHAUST), "--num_modes", "1",
           "--cpu", "4", "--out", str(outp)]
    try:
        subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    except Exception:
        return None
    if outp.exists():
        for line in open(outp):
            if line.startswith("REMARK VINA RESULT"):
                return float(line.split()[3])
    return None


def main():
    boxes = pd.read_csv(OUTD / "docking_boxes.csv").set_index("pdb")
    df = pd.read_csv(ROOT / "toxicodynamics/data/df_final_admet.csv",
                     usecols=['ligand_id', 'Cleaned SMILES', 'Butina_clusters', 'MW, g/mol'] + TARGETS)
    df = df.dropna(subset=['Cleaned SMILES'])
    # diverse sample: one per random Butina cluster, spanning MW
    rng = np.random.default_rng(0)
    samp = df.groupby('Butina_clusters', group_keys=False).apply(lambda g: g.sample(1, random_state=0))
    samp = samp.sort_values('MW, g/mol').iloc[::max(1, len(samp)//N_LIG)][:N_LIG].reset_index(drop=True)
    print(f"sample: {len(samp)} ligands x {len(TARGETS)} targets x {len(SCORINGS)} scorings", flush=True)

    # prep ligands
    ligpaths = {}
    for _, r in samp.iterrows():
        p = WORK / f"lig_{r['ligand_id']}.pdbqt"
        if p.exists() or prep_ligand(r['Cleaned SMILES'], p):
            ligpaths[r['ligand_id']] = p
    print(f"prepped {len(ligpaths)} ligands", flush=True)

    recs = []
    csvp = OUTD / "redock_scores.csv"
    t0 = time.time()
    for ti, tgt in enumerate(TARGETS):
        if tgt not in boxes.index: continue
        b = boxes.loc[tgt]; box = [b.center_x, b.center_y, b.center_z, b.size_x, b.size_y, b.size_z]
        rec = RECD / f"{tgt}_clean.pdbqt"
        for lid, lp in ligpaths.items():
            row = {"ligand_id": lid, "target": tgt,
                   "orig_vina": float(samp.set_index('ligand_id').loc[lid, tgt])}
            for sc in SCORINGS:
                row[sc] = dock(rec, lp, box, sc, WORK / f"o_{lid}_{tgt}_{sc}.pdbqt")
            recs.append(row)
            pd.DataFrame(recs).to_csv(csvp, index=False)   # incremental save
        print(f"[{ti+1}/{len(TARGETS)}] {tgt} done, elapsed {(time.time()-t0)/60:.1f} min", flush=True)

    R = pd.DataFrame(recs)
    # ---- invariance analysis ----
    def panel(col):
        M = R.pivot_table(index='ligand_id', columns='target', values=col)
        return M.dropna(axis=0, how='any')
    out = {"n_runs": int(len(R)), "targets": TARGETS, "exhaustiveness": EXHAUST}
    Pv = panel('vina'); Pd = panel('vinardo')
    common = Pv.index.intersection(Pd.index)
    Pv, Pd = Pv.loc[common], Pd.loc[common]
    if len(common) >= 8 and Pv.shape[1] >= 3:
        def eff_pc1(M):
            Z = (M - M.mean(0)) / (M.std(0, ddof=1) + 1e-9)
            ev = np.linalg.eigvalsh((Z.values.T @ Z.values) / (len(M) - 1))[::-1]
            pc1 = Z.values @ np.linalg.eigh((Z.values.T @ Z.values) / (len(M) - 1))[1][:, -1]
            return float(ev.sum()**2 / (ev**2).sum()), float(ev[0]/ev.sum()), pc1
        ev_v, pc1f_v, sv = eff_pc1(Pv); ev_d, pc1f_d, sd = eff_pc1(Pd)
        out["n_common_ligands"] = int(len(common))
        out["eff_rank_vina"] = ev_v; out["pc1_frac_vina"] = pc1f_v
        out["eff_rank_vinardo"] = ev_d; out["pc1_frac_vinardo"] = pc1f_d
        out["PC1_vina_vs_vinardo_abscorr"] = float(abs(np.corrcoef(sv, sd)[0, 1]))
        out["per_target_vina_vinardo_corr"] = {t: float(np.corrcoef(Pv[t], Pd[t])[0, 1]) for t in Pv.columns}
        # reproducibility vs original df_final vina
        po = panel('orig_vina').loc[common]
        out["per_target_redock_vs_original_corr"] = {t: float(np.corrcoef(Pv[t], po[t])[0, 1]) for t in Pv.columns}
    (OUTD / "rescore_invariance_real_summary.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
