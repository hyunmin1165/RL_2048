#!/usr/bin/env bash
# Reporting evals for the selected R402 checkpoint g1500000 (aux patterns), 11-28, after the R402 full run.
# Selection was done only with internal evals (plan_eval/R402_summary.md); these numbers are for reporting.
#   1. internal greedy 10,000 games (default seed 10,000,000, same as evalint10k/R401g2M.json) -> pure RL comparison
#   2. official 100 games: pure RL (greedy), learned-spawn depth 1, learned-spawn depth 2 (same commands as R401g2M*)
# Progress: rl2048/outputs/exp/plan_queue/R402_official.log
cd "$(dirname "$0")" || exit 1
PY=../../rl2048/.venv/Scripts/python.exe
O=../../rl2048/outputs/exp
L=$O/plan_queue/R402_official.log
SP=$O/spawn_model/model_1000.json
W=$O/R402/weights_g1500000.npz
log() { echo "$(date '+%Y-%m-%d %H:%M:%S') $*" >> $L; }
log "start (pid $$)"
if [ ! -f $O/evalint10k/R402g15M.json ]; then
  log "internal greedy 10k start"
  $PY nt6aux.py evalint --weights $W --games 10000 --save $O/evalint10k/R402g15M.json >> $L 2>&1
  log "internal greedy 10k end rc=$?"
fi
if [ ! -f $O/R402g15M_eval/summary.json ]; then
  log "official greedy start"
  $PY nt6aux.py evalofficial --id R402g15M --weights $W --workers 6 >> $L 2>&1
  log "official greedy end rc=$?"
fi
if [ ! -f $O/R402g15MS1L_eval/summary.json ]; then
  log "official depth 1 start"
  $PY nt6aux.py evalofficial --id R402g15MS1L --weights $W --depth 1 --thr 0 --workers 6 --max-steps 50000 --spawn-model $SP >> $L 2>&1
  log "official depth 1 end rc=$?"
fi
if [ ! -f $O/R402g15MS2L_eval/summary.json ]; then
  log "official depth 2 start"
  $PY nt6aux.py evalofficial --id R402g15MS2L --weights $W --depth 2 --thr 0 --workers 6 --max-steps 50000 --spawn-model $SP >> $L 2>&1
  log "official depth 2 end rc=$?"
fi
log "finished"
