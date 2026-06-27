#!/usr/bin/env bash
# Reproduce the headline (fast, self-contained) results of the docking-RMT diagnostic.
#
# Usage:
#   bash run_repro.sh
#
# Environment:
#   DOCKING_RMT_ROOT defaults to this repo's root (scripts also auto-resolve it
#   from their own location). Set it only if you run scripts from elsewhere.
set -euo pipefail

# repo root = directory containing this script
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export DOCKING_RMT_ROOT="$ROOT"
cd "$ROOT/negative_results_paper/analysis"

PY="${PYTHON:-python}"
echo "== DOCKING_RMT_ROOT = $DOCKING_RMT_ROOT"
echo "== python = $($PY --version 2>&1)"
echo

run () { echo "### $1"; "$PY" "$1"; echo; }

# 1. Headline RMT diagnostic: eff dim ~1.83, PC1 ~73%, lambda1 ~32.2, fig:nulls
run rmt_nulls.py

# 2. "Docking is size": size-residualized eff dim ~2.54, PC1 ~62%, fig:dsize
run physchem_depth.py

# 3. Cluster-bootstrap robustness of eff dim: 95% CI ~[1.78, 1.89], entropy-rank ~3.9
run rank_robustness.py

# 4. Synthetic RMT calibration (seed 0; no data file needed), fig:synthcal
run rmt_synthetic_validation.py

# 5. Live panel-spectrum figure on df_final_v4 (fig:ld50_spectrum) + pdf twin
run fig_panel_spectrum_v4.py

echo "== DONE. Figures written under negative_results_paper/figures/ ; summaries (*_summary.json) under negative_results_paper/analysis/."
echo "== For the full pipeline (DOCKSTRING, RF-Score, decoys, residue spectrum) see DOWNLOAD_MANIFEST.md."
