#!/bin/bash
cd "$(dirname "$0")"
PY="$HOME/miniconda3/envs/toxic_agent_conda_env/bin/python"
# 1) wait for set-building to finish
while pgrep -f "bin/python decoy_build" >/dev/null; do sleep 30; done
echo "BUILD DONE $(date); sets=$(ls decoy_sets/*.csv|wc -l)" > decoy_full_status.txt
# 2) launch 6 docking jobs
for i in 0 1 2 3 4 5; do
  KMP_DUPLICATE_LIB_OK=TRUE $PY decoy_dock.py $(cat decoy_group_$i.txt) > decoy_dock_g$i.log 2>&1 &
done
# 3) wait for all docking to finish
while pgrep -f "bin/python decoy_dock" >/dev/null; do sleep 60; done
{ echo "DOCKING DONE $(date)"; for f in decoy_scores/*.csv; do echo "$(basename $f .csv): $(tail -n +2 $f|grep -c .) rows"; done; } >> decoy_full_status.txt
