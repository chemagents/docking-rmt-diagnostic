#!/bin/bash
cd "$(dirname "$0")"
PY="$HOME/miniconda3/envs/toxic_agent_conda_env/bin/python"
# wait until orchestrator has marked docking done
while ! grep -q "DOCKING DONE" decoy_full_status.txt 2>/dev/null; do sleep 120; done
sleep 20
KMP_DUPLICATE_LIB_OK=TRUE $PY decoy_enrich.py > decoy_enrich.log 2>&1
echo "ENRICH DONE $(date)" > decoy_enrich_done.flag
