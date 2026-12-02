#!/usr/bin/env bash
# Depth-2 internal check (user request 11-28 "확인 평가 돌려"): R402g15M (aux patterns) vs R401g2M (final model),
# both with the learned spawn model, depth 2, on FRESH seeds 80,000,000 + k*1,000,000 (k = 0..5), 500 games each
# -> 3,000 games per model, same seeds for both. Decision rule (set before running): if R402g15M - R401g2M
# exceeds 2 SE, aux + depth 2 is stronger -> candidate to replace the final model (the user decides).
# Progress: rl2048/outputs/exp/plan_queue/R402d2_status.log.  Stop: scripts/stop_r402_d2check.ps1
cd "$(dirname "$0")" || exit 1
PY=../../rl2048/.venv/Scripts/python.exe
O=../../rl2048/outputs/exp
Q=$O/plan_queue
E=$O/plan_eval/R402d2
SP=$O/spawn_model/model_1000.json
mkdir -p "$Q" "$E"
log() { echo "$(date '+%Y-%m-%d %H:%M:%S') $*" >> "$Q/R402d2_status.log"; }
log "runner started (pid $$)"
[ -f "$Q/STOP_R402d2" ] && { log "STOP_R402d2 found -> not starting"; exit 0; }
J=$Q/evals_R402d2.txt
: > $J
# aux model first (about 2x slower per game), so the long jobs start first
for k in 0 1 2 3 4 5; do
  out=$E/r402g15M_d2_s$k.json
  printf '%s\t%s\n' "$out" "$PY nt6aux.py evalint --weights $O/R402/weights_g1500000.npz --games 500 --depth 2 --thr 0 --seed $((80000000 + 1000000*k)) --spawn-model $SP --save $out" >> $J
done
for k in 0 1 2 3 4 5; do
  out=$E/r401g2M_d2_s$k.json
  printf '%s\t%s\n' "$out" "$PY nt6.py evalint --weights $O/R401/weights_g2000000.npy --games 500 --depth 2 --thr 0 --seed $((80000000 + 1000000*k)) --spawn-model $SP --save $out" >> $J
done
log "evaluations start ($(wc -l < $J) jobs, 6 at a time)"
$PY queue_evals.py --jobs $J --parallel 6 > /dev/null 2>> "$Q/R402d2_status.log"
log "evaluations end ($(grep -c 'rc=0' $Q/evals_R402d2.log) ok, $(grep -c 'rc=[1-9]' $Q/evals_R402d2.log) failed)"
$PY summarize_r402_d2check.py > /dev/null 2>> "$Q/R402d2_status.log"
log "summary written to $O/plan_eval/R402d2_summary.md"
log "runner finished"
