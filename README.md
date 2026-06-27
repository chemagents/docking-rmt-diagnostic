# docking-rmt-diagnostic

Reproducibility package for the JCIM manuscript **"Random Matrix Diagnostics
Reveal Low-Dimensional Antitarget Docking Profiles."** Using random-matrix-theory
(RMT) spectral diagnostics, the paper shows that blocks of molecular-docking
descriptors (antitarget docking profiles) are **low-rank and structure-redundant**:
a 44-target antitarget panel has an *effective dimension of only ~1.83* with PC1
capturing ~73% of variance, that PC1 is essentially molecular size, and adding
docking features on top of a structure baseline does not improve LD50 prediction.
This repository bundles the analysis code, the processed data needed to reproduce
the headline numbers, every per-experiment provenance artifact, and the manuscript.

---

## Repository layout

```
docking-rmt-diagnostic/
├── df_final_v4.csv                     # canonical System-2 master table (75M, 12651 rows,
│                                       #   'Butina_clusters' + 44 antitarget docking cols)
├── Activity/                           # System-1 (pesticide) RTE features + activity data
│   ├── data.csv
│   ├── rmt_canpest/features/protein-related/rte.csv
│   ├── rmt_canpest/data/fp_rdkit2d.npy
│   └── admet_rmt_nw_ld50_standalone/data/receptor_panel_annotation_from_article.csv
├── toxicodynamics/
│   ├── data/                           # ADMET master variant + identifiers + embeddings + receptors
│   │   ├── df_final_admet.csv (75M), identifiers.csv, tox21_moleculenet.csv,
│   │   ├── chemberta_mtr_emb.npy (19M), 44pockets_analysis.csv
│   │   └── receptors/*.pdbqt           # cleaned receptor panel (50 files, 25M)
│   └── mie_analysis/
│       ├── tables/                     # LD50 cliff / selectivity tables (oof_preds.npz, cliffs.csv, ...)
│       ├── make_cliffs.py, make_selective.py   # upstream compute (patched, portable)
├── negative_results_paper/
│   ├── analysis/                       # all analysis *.py (69) + *_summary.json (61) + CSV/NPY artifacts
│   │   ├── fold_index.csv              # deterministic 5-fold Butina-group CV index (emitted)
│   │   └── make_aop_matrix.py          # vendored from toxicodynamics/mie_analysis/ (paths rewritten)
│   ├── figures/                        # 21 referenced PNGs + 1 vector twin (rmt_docking_panel_spectrum.pdf)
│   ├── manuscript_jcim.tex
│   └── manuscript_jcim.pdf
├── README.md, environment.yml, requirements.txt
├── LICENSE (MIT, code), LICENSE-data (CC-BY 4.0, derived data)
├── CITATION.cff, DOWNLOAD_MANIFEST.md, .gitignore, run_repro.sh
```

The repo layout **mirrors the original source tree** so that the scripts'
ROOT-relative reads keep resolving: each analysis script lives at
`negative_results_paper/analysis/X.py`, and `Path(__file__).resolve().parents[2]`
therefore equals the repo root.

---

## Environment setup

Recommended (conda; full byte-for-byte environment, Python 3.9):

```bash
conda env create -f environment.yml
conda activate docking-rmt-diagnostic
```

Or with pip (core stack only):

```bash
pip install -r requirements.txt
```

`torch`/`chemprop` (D-MPNN secondary check) and `oddt` (RF-Score rescoring) are
**optional** and commented out in `requirements.txt`; they are only needed for the
secondary checks noted below.

### `DOCKING_RMT_ROOT`

Scripts auto-resolve the repository root from their own location
(`Path(__file__).resolve().parents[2]`), so **you normally do not need to set
anything**. The optional environment variable `DOCKING_RMT_ROOT` overrides this
and is only useful if you copy/run a script from outside the repo tree:

```bash
export DOCKING_RMT_ROOT=/path/to/docking-rmt-diagnostic
```

---

## Reproduce key results

Fast, fully self-contained headline results (all read only bundled data):

```bash
bash run_repro.sh
```

| Headline claim | Command | Expected output |
|---|---|---|
| **Effective dim ≈ 1.83**, PC1 ≈ 73% (λ₁ ≈ 32.2) of the 44-target panel; fig:nulls | `python negative_results_paper/analysis/rmt_nulls.py` | `rmt_nulls_summary.json`: `obs_eff_rank≈1.834`, `pc1_frac≈0.733`, `obs_top5_eig[0]≈32.2`; writes `figures/rmt_nulls_spectrum.png` |
| **Cluster-bootstrap 95% CI [1.78, 1.89]** on eff dim; entropy-rank ≈ 3.9 | `python negative_results_paper/analysis/rank_robustness.py` | `rank_robustness_summary.json`: `cluster_bootstrap_eff_rank.ci95≈[1.785,1.889]`, `pearson.entropy_rank≈3.897` |
| **"Docking is size":** size-residualized eff dim ≈ 2.54, PC1 ≈ 62%; fig:dsize | `python negative_results_paper/analysis/physchem_depth.py` | `physchem_depth_summary.json`: `raw_docking eff_rank≈1.834`, size-residualized ≈ 2.544, PC1 ≈ 62% |
| **Model landscape** (Table 1) increments over a structure baseline (XGB dock −0.0071, HGB −0.0102, residue −0.033/−0.041; struct R² 0.529/0.516) | `python negative_results_paper/analysis/model_landscape_rigor.py` †| `model_landscape_rigor_summary.json` (NB-corrected means/CIs) |
| **Scaffold-split** cleanest negative: dock increment **−0.012 [−0.023, −0.001]** | `python negative_results_paper/analysis/model_landscape_scaffold.py` †| `model_landscape_scaffold_summary.json`: `xgb dock_increment_NB ≈ -0.0117`, `ci95≈[-0.0226,-0.0009]` |
| **DOCKSTRING 58-target eff dim 2.27 [2.24, 2.30]** (external panel) | `python negative_results_paper/analysis/review_fig_dockstring.py` | `figures/dockstring_validation.png` from bundled `review_dockstring_rmt_summary.json` (eff 2.266, PC1 0.659). Full recompute needs the DOCKSTRING TSV — see DOWNLOAD_MANIFEST.md |
| **Synthetic RMT calibration** (seed 0, no data); fig:synthcal | `python negative_results_paper/analysis/rmt_synthetic_validation.py` | `rmt_synthetic_validation_summary.json`; `figures/rmt_synthetic_validation.png` |
| **Live panel-spectrum** figure on df_final_v4; fig:ld50_spectrum | `python negative_results_paper/analysis/fig_panel_spectrum_v4.py` | `figures/rmt_docking_panel_spectrum.png` + `.pdf` |

† These scripts use the residue-SVD column and therefore read `residue_matrices/`
(~475 MB, **bundled** at the repo root). The *printed* Table-1 numbers also reside in
the bundled `*_summary.json`, so the table reproduces from summaries alone; the
residue-SVD recompute reads the bundled matrices directly.

Other load-bearing numbers and their provenance scripts: RF-Score eff dim 1.42
(`rescore_ml_rfscore.py`, needs ODDT pickle — linked), redocking validation
(`redock_validation.py` → `redock_validation_summary.json`), target-fishing
(`mie_targetfishing.py`), decoy enrichment median ROC-AUC 0.69 (`decoy_enrich.py`,
reads bundled `decoy_scores/`), ChEMBL experimental dimensionality ~2× docking
(`chembl_matched_stats.py`).

### Cross-version note (body vs SI)

The body uses **df_final_v4** (eff dim 1.83 / PC1 73%). A few SI/cross-version
artifacts are computed on the older **df_final_admet** table and read ~2.0 / PC1 68%
(`rmt_atlas_summary.json`, and the stale orphans `rmt_docking_panel_summary.json`,
`entropy_rank_summary.json`). This is the disclosed "1.83–2.01, PC1 68–73%" range;
the orphan scripts are shipped for provenance but reproduce the *older* numbers.

---

## Data

**Bundled (processed/derived, CC-BY 4.0 — Zenodo-ready, total ≈ 760 MB):**

| File / dir | Size | Role |
|---|---|---|
| `df_final_v4.csv` | 75M | canonical System-2 table (read by ~25 scripts) |
| `residue_matrices/` | 475M | per-residue interaction matrices (residue-SVD column of Table 1; fig:residue_spectrum) |
| `toxicodynamics/data/df_final_admet.csv` | 75M | ADMET master variant (atlas / SI / D-MPNN / ChemBERTa) |
| `toxicodynamics/data/df_final.csv` | 55M | superseded master (cross-version orphan scripts; disclosed 1.83–2.01 range) |
| `toxicodynamics/data/chemberta_mtr_emb.npy` | 19M | ChemBERTa-MTR embeddings |
| `toxicodynamics/data/receptors/` | 25M | cleaned receptor panel (50 PDBQT) |
| `Activity/` | 16M | System-1 pesticide RTE features + data + fingerprints |
| `negative_results_paper/analysis/decoy_scores/`, `decoy_sets/` | <1M | decoy-docking intermediates (fig:decoy) |
| `toxicodynamics/data/{identifiers,tox21_moleculenet,44pockets_analysis}.csv` | <1M–1M | identifiers / Tox21 / pocket annotation |
| `toxicodynamics/mie_analysis/tables/` | ~0.5M | LD50 cliff / selectivity tables |
| `negative_results_paper/analysis/*.{csv,npy,json}` | ~6M | per-experiment provenance artifacts + summaries |
| `negative_results_paper/figures/` | ~5M | 21 referenced figures + 1 vector twin |

No single bundled file is ≥ 100 MB (GitHub hard limit OK); total ≈ 760 MB (< 1 GB).
**Every cited figure re-renders and every cited number recomputes from the bundled data alone**,
except the upstream recompute of the three linked third-party items below.

**External / linked only (NOT re-hosted — see DOWNLOAD_MANIFEST.md):**
- DOCKSTRING 58-target panel — figshare DOI **10.6084/m9.figshare.16511577**
  (fig:dockstring re-renders from the bundled summary; only the upstream recompute needs the TSV)
- RF-Score v1 model `RFScore_v1_pdbbind2016.pickle` — ODDT, https://github.com/oddt/oddt
  (scores + summaries bundled; only re-scoring needs the pickle + `oddt`)
- ld50-antitargets raw resource — https://github.com/chemagents/ld50-antitargets (upstream provenance)
- ChEMBL release 34 (online; captured in `chembl_affinity_long.csv`)

---

## Note on folds (determinism)

All cross-validation splits are **deterministic** from **random seed 0** plus the
precomputed **`Butina_clusters`** column in `df_final_v4.csv` (8150 clusters over
12651 molecules). To spare reviewers from re-deriving Butina clusters, this repo
ships an explicit per-row fold map:

- `negative_results_paper/analysis/fold_index.csv` — 5-fold `GroupKFold` over
  `Butina_clusters` (columns: `row_index, ligand_id, Butina_clusters, fold`;
  fold sizes 2531/2530/2530/2530/2530).

Scaffold-split analyses (`model_landscape_scaffold.py`) instead group by Bemis–Murcko
scaffold (2039 groups), also seeded at 0. `real_butina_sizes.npy` records the cluster-size
distribution used by the clustered null calibration.

---

## License

- **Code** (all `*.py`, `*.sh`): MIT — see `LICENSE`.
- **Derived data**: CC-BY 4.0 — see `LICENSE-data`.
- **Linked third-party inputs** retain their original licenses — see `DOWNLOAD_MANIFEST.md`.

See `CITATION.cff` for citation metadata. **Author block is not finalized** (placeholders
marked `TBD`); update authors/affiliations/ORCIDs before release.
