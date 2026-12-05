#!/bin/bash
# Waits until the Gate-1 eval chain and the sensitivity probe have released all GPUs, then launches Stage C (in the container).
R=/mnt/work/dev_patel/lora_research/runs
log() { echo "[$(date '+%F %T')] stagec_launcher: $*" >> $R/scheduler.log; }
log waiting
while pgrep -f "sensitivity_probe.py|offline_lora_diag.py|run_gate_pilot_eval.sh|run_sensitivity_probe.sh" > /dev/null; do sleep 60; done
log "GPUs free; launching scheduler_pinned experiments_stagec.json"
cd /home/dev_patel/lora_research/scripts
exec python3 -u scheduler_pinned.py experiments_stagec.json > $R/scheduler_stagec.stdout 2>&1
