#!/usr/bin/env bash
# Official 100-game evaluations of the final model R401g2M with the LEARNED spawn model at search depth 2 and 3
# (user request 11-27). Started detached from Claude; progress in plan_queue/depth_official.log.
cd "$(dirname "$0")" || exit 1
PY=../../rl2048/.venv/Scripts/python.exe
O=../../rl2048/outputs/exp
L=$O/plan_queue/depth_official.log
mkdir -p $O/plan_queue
log() { echo "$(date '+%Y-%m-%d %H:%M:%S') $*" >> $L; }
SP=$O/spawn_model/model_1000.json
W=$O/R401/weights_g2000000.npy
log "start (pid $$)"
if [ ! -f $O/R401g2MS2L_eval/summary.json ]; then
  log "depth 2 start"
  $PY nt6.py evalofficial --id R401g2MS2L --weights $W --depth 2 --thr 0 --workers 6 --max-steps 50000 --spawn-model $SP >> $L 2>&1
  log "depth 2 end rc=$?"
fi
if [ ! -f $O/R401g2MS3L_eval/summary.json ]; then
  log "depth 3 start (prob pruning 0.001, active from the 3rd chance layer)"
  $PY nt6.py evalofficial --id R401g2MS3L --weights $W --depth 3 --thr 0.001 --workers 6 --max-steps 50000 --spawn-model $SP >> $L 2>&1
  log "depth 3 end rc=$?"
fi
log "finished"
