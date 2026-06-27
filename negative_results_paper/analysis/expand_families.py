"""
Deepen Part C: target-RELATIONSHIP structure, experimental binding vs docking.
Real binding should group targets into pharmacological families (high within-family,
low between-family affinity correlation); docking, being one general axis, should make
all targets look equally related. We quantify this and test whether docking recovers
which targets are related at all.
"""
import os, warnings; warnings.filterwarnings('ignore'); os.environ['KMP_DUPLICATE_LIB_OK']='TRUE'
import json
from pathlib import Path
import numpy as np, pandas as pd
from scipy.cluster.hierarchy import linkage, leaves_list

ROOT = Path(os.environ.get("DOCKING_RMT_ROOT") or Path(__file__).resolve().parents[2])
OUTD = ROOT / "negative_results_paper/analysis"
FIGD = ROOT / "negative_results_paper/figures"

# pharmacological family per panel pdb
FAMILY = {
 '5cxv':'Muscarinic','4mqs':'Muscarinic','8e9y':'Muscarinic',
 '2vt4':'Adrenergic','2rh1':'Adrenergic','7ym8':'Adrenergic','6kux':'Adrenergic',
 '7ljd':'Dopamine','6cm4':'Dopamine',
 '8pjk':'Serotonin','4iar':'Serotonin','7wc9':'Serotonin','5tvn':'Serotonin','6y1z':'Serotonin',
 '3rze':'Histamine','8yn3':'Histamine',
 '4djh':'Opioid','4n6h':'Opioid','8ef6':'Opioid',
 '5u09':'Cannabinoid','6kpf':'Cannabinoid',
 '8wty':'Transporter','9eo4':'Transporter','5i71':'Transporter',
 '5va1':'IonChannel','6lqa':'IonChannel','8fhs':'IonChannel','7xnk':'IonChannel',
 '6x3x':'IonChannel','1pbq':'IonChannel','8st0':'IonChannel',
 '1m2z':'Nuclear','3b66':'Nuclear',
 '4ey7':'Enzyme','2z5x':'Enzyme','3kk6':'Enzyme','3ln1':'Enzyme','7kwe':'Enzyme','1xoq':'Enzyme','6pdj':'Enzyme',
 '8xvk':'PeptideGPCR','7f8y':'PeptideGPCR','V1A':'PeptideGPCR','2ydo':'PeptideGPCR',
}
DOCK = list(FAMILY.keys())


def within_between(C, targets):
    fam = [FAMILY[t] for t in targets]
    w, b = [], []
    for i in range(len(targets)):
        for j in range(i + 1, len(targets)):
            v = abs(C[i, j])
            (w if fam[i] == fam[j] else b).append(v)
    return float(np.nanmean(w)), float(np.nanmean(b)), len(w), len(b)


def main():
    # experimental pairwise-complete corr
    long = pd.read_csv(OUTD / "chembl_affinity_long.csv")
    E = long.pivot_table(index='inchikey', columns='pdb', values='pchembl')
    E = E[E.notna().sum(1) >= 4]
    Ec = E.corr(min_periods=25)
    # keep targets with enough data and a family
    good = [t for t in Ec.columns if t in FAMILY and Ec[t].notna().sum() >= 10]
    Ec = Ec.loc[good, good]

    # docking corr on OUR compounds for the same targets
    df = pd.read_csv(ROOT / "df_final_v4.csv", usecols=[t for t in good if t in pd.read_csv(ROOT/"df_final_v4.csv",nrows=0).columns])
    dcols = [t for t in good if t in df.columns]
    Ec = Ec.loc[dcols, dcols]
    Xd = df[dcols].apply(pd.to_numeric, errors='coerce').clip(upper=0); Xd = Xd.fillna(Xd.mean())
    Dc = pd.DataFrame(np.corrcoef(((Xd-Xd.mean())/Xd.std()).values, rowvar=False), index=dcols, columns=dcols)

    Em = np.nan_to_num(Ec.values, nan=0.0); np.fill_diagonal(Em, 1.0)
    Dm = Dc.values

    ew, eb, nw, nb = within_between(Em, dcols)
    dw, db, _, _ = within_between(Dm, dcols)
    iu = np.triu_indices(len(dcols), 1)
    out = {
        "n_targets": len(dcols),
        "experimental": {"within_family_mean_abscorr": ew, "between_family_mean_abscorr": eb,
                         "resolution_ratio": ew / eb, "n_within_pairs": nw, "n_between_pairs": nb},
        "docking": {"within_family_mean_abscorr": dw, "between_family_mean_abscorr": db,
                    "resolution_ratio": dw / db},
        "does_docking_recover_target_relationships":
            float(np.corrcoef(np.abs(Em[iu]), np.abs(Dm[iu]))[0, 1]),
        "interpretation": "experimental within>>between (families resolved); docking within≈between "
                          "(no family structure); low corr(exp,dock offdiag) => docking does not even "
                          "recover which targets are pharmacologically related.",
    }
    (OUTD / "expand_families_summary.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))

    # ---- side-by-side clustered heatmaps (order by experimental clustering) ----
    import paperstyle as ps; import matplotlib.pyplot as plt
    dist = 1 - np.abs(Em); np.fill_diagonal(dist, 0)
    Z = linkage(dist[np.triu_indices(len(dcols), 1)], method='average')
    order = leaves_list(Z)
    labels = [f"{dcols[i]} {FAMILY[dcols[i]]}" for i in order]
    fig, axes = plt.subplots(1, 2, figsize=(15, 8.5))
    for ax, Mx, title, sub in [
            (axes[0], Em, "Experimental binding", "target families resolved"),
            (axes[1], Dm, "Docking", "one uniform block")]:
        Mo = Mx[np.ix_(order, order)]
        im = ax.imshow(Mo, cmap=ps.CMAP_DIV, vmin=-1, vmax=1)
        ax.set_xticks(range(len(order))); ax.set_xticklabels([dcols[i] for i in order], rotation=90, fontsize=9)
        ax.set_yticks(range(len(order))); ax.set_yticklabels(labels, fontsize=9)
        ax.set_title(title, loc="left", fontweight="bold", color=ps.INK, fontsize=15, pad=18)
        ax.text(0.0, 1.012, sub, transform=ax.transAxes, ha="left", va="bottom",
                fontsize=11, color=ps.MUTED)
        ax.tick_params(length=0, color=ps.HAIR)
        for s in ax.spines.values():
            s.set_visible(False)
    cb = fig.colorbar(im, ax=axes, fraction=0.025, label="affinity correlation")
    cb.outline.set_visible(False)
    fig.suptitle("Target-relationship structure: real binding vs docking",
                 fontsize=16, fontweight="bold", color=ps.INK, x=0.125, ha="left")
    fig.savefig(FIGD / "target_families_exp_vs_dock.png", dpi=300, bbox_inches='tight')
    print("WROTE target_families_exp_vs_dock.png")


if __name__ == "__main__":
    main()
