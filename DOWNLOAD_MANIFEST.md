# External / linked inputs (NOT redistributed in this repo)

This repository bundles the **processed/derived** data needed to reproduce the
manuscript's headline numbers and to re-render every figure (see README.md).
A small number of **large, third-party, or non-deterministic** inputs are *not*
re-hosted here. To re-run the full upstream compute for those specific items,
download the inputs below and place them at the indicated repo-relative paths.

All headline numbers and figures reproduce **offline from the bundled artifacts**
without any of these downloads. The downloads are only needed to recompute the
upstream summaries listed under each item.

---

## 1. DOCKSTRING 58-target docking panel
- **File:** `dockstring-dataset.tsv` (~99 MB)
- **Place at:** repository root → `./dockstring-dataset.tsv`
- **Source:** DOCKSTRING (García-Ortegón et al., *J. Chem. Inf. Model.* 2022).
  figshare DOI: **10.6084/m9.figshare.16511577**
  https://doi.org/10.6084/m9.figshare.16511577
- **Used by:** `negative_results_paper/analysis/review_dockstring_rmt.py`
  (recomputes `review_dockstring_rmt_summary.json`; effective dimension 2.27 [2.24, 2.30]).
- **Note:** `fig:dockstring` (`figures/dockstring_validation.png`) re-renders offline
  from the bundled `review_dockstring_rmt_summary.json`; only the upstream recompute needs the TSV.

## 2. RF-Score v1 ML re-scoring model (ODDT)
- **File:** `RFScore_v1_pdbbind2016.pickle` (~19 MB)
- **Place at:** `./negative_results_paper/analysis/RFScore_v1_pdbbind2016.pickle`
- **Source:** Open Drug Discovery Toolkit (ODDT)
  https://github.com/oddt/oddt  (RFScore_v1, trained on PDBbind 2016)
- **Used by:** `rescore_ml_rfscore.py`, `rescore_ml_rfscore_v2.py`
  (eff dim 1.42 [1.25, 1.70], PC1 84%). Requires `oddt` (see requirements.txt).
- **Note:** the bundled `rescore_ml_rfscore_scores.csv` /
  `rescore_ml_rfscore_v2_scores.csv` + summaries already contain the reported numbers.

## 3. ld50-antitargets raw resource (receptors + raw 44-antitarget LD50 docking)
- **Source:** https://github.com/chemagents/ld50-antitargets  (Nikitin et al., 2025)
- **Provenance for:** the cleaned receptor panel bundled at
  `toxicodynamics/data/receptors/*.pdbqt` and the raw docking inputs behind
  `df_final_v4.csv`. Provided for full upstream provenance; not required to
  reproduce any bundled number.

## 4. ChEMBL experimental affinities (online, non-deterministic)
- **Source:** ChEMBL release 34 (web API), queried by
  `chembl_affinity_fingerprint.py` / `chembl_mechanism_fetch.py`.
- **Note:** online queries are non-deterministic over time. The captured result is
  bundled as `negative_results_paper/analysis/chembl_affinity_long.csv` (~5 MB),
  from which all ChEMBL-dependent figures/numbers reproduce offline.

---

## Now bundled (previously external) — no download needed

The following large/intermediate inputs are **bundled in this repository**, so every
cited figure re-renders and every cited number recomputes from the repo alone:

- **`residue_matrices/` (47 per-protein CSVs, ~475 MB)** — per-residue interaction
  matrices (no in-repo generator; they come from the raw docking pipeline). Bundled at
  the repo root so `fig:residue_spectrum` (`figures/rmt_residue_pooled_spectrum.png`) and
  the residue-SVD column of Table 1 / Table `ressweep` recompute directly. The printed
  numbers also reside in `rmt_residue_pooled_summary.json`, `rmt_residue_per_protein.csv`,
  `model_landscape_rigor_summary.json`, `review_residue_sweep_summary.json`, `docking_boxes.csv`.
- **`negative_results_paper/analysis/decoy_scores/` (42 CSVs) + `decoy_sets/`** — decoy-docking
  intermediates. Bundled so `fig:decoy` (`figures/decoy_enrichment.png`, median ROC-AUC 0.69)
  re-renders; numbers also in `decoy_enrich_summary.json`. To regenerate the poses from
  scratch: `decoy_build.py → decoy_dock.py → decoy_enrich.py` (needs `docking_boxes.csv`,
  `decoy_targets.json`, the receptor PDBQTs in `toxicodynamics/data/receptors/`, and a
  docking engine, e.g. smina/AutoDock-Vina).
- **`toxicodynamics/data/df_final.csv` (55 MB)** — the superseded master table read by the
  cross-version orphan scripts (`rmt_docking_panel.py`, `rmt_negcontrol_ld50.py`); bundled so
  the disclosed "1.83–2.01 / PC1 68–73%" cross-version range is reproducible.
