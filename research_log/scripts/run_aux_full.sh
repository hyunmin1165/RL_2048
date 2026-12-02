#!/usr/bin/env bash
# R402 = full auxiliary-pattern run (memory "aux-full-run-plan", 13_plan_experiments.md). Started detached.
# Progress: rl2048/outputs/exp/plan_queue/R402_status.log.  Stop at any time: scripts/stop_aux_full.ps1
# (or create plan_queue/STOP_R402: the runner then stops before its next step).
#   1. train nt6aux.py from R401g2M, TC alpha 0.001, 6 threads, 5,000,000 games, checkpoint every 500k (+TC)
#   2. selection: depth-1 (learned spawn model) 5 x 1,000 games for every checkpoint; control R401 g2M..final
#   3. confirmation: best checkpoint vs R401g2M, fresh seeds, 20 x 1,000 games each
#   4. summary -> plan_eval/R402_summary.md
cd "$(dirname "$0")" || exit 1
PY=../../rl2048/.venv/Scripts/python.exe
O=../../rl2048/outputs/exp
Q=$O/plan_queue
E=$O/plan_eval/R402
SP=$O/spawn_model/model_1000.json
mkdir -p "$Q" "$E" "$O/logs"
log() { echo "$(date '+%Y-%m-%d %H:%M:%S') $*" >> "$Q/R402_status.log"; }
stop_requested() { [ -f "$Q/STOP_R402" ] && { log "STOP_R402 found -> stopping before: $1"; exit 0; }; }
log "runner started (pid $$)"

stop_requested "training"
if [ ! -f $O/R402/run_info.json ]; then
  if [ -d $O/R402 ]; then
    log "R402 folder exists without run_info.json (interrupted run) -> not restarting automatically"; exit 1
  fi
  log "training start: 5,000,000 games"
  $PY nt6aux.py train --threads 6 --id R402 --init $O/R401/weights_g2000000.npy --init-tc $O/R401/ckpt_g2000000 \
    --stages 2 --stage-exp 14 --tc --alpha 0.001 --mode backward --seed 12 --games 5000000 --minutes 480 \
    --log-every 20000 --save-at $(seq -s, 500000 500000 5000000) --checkpoint-tc --eval-games 0 > $O/logs/R402.log 2>&1
  log "training end rc=$? ($(tail -n 1 $O/logs/R402.log))"
fi

stop_requested "selection evaluations"
J=$Q/evals_R402_select.txt
: > $J
for f in $(ls $O/R402/weights_*.npz 2>/dev/null); do
  n=$(basename $f .npz); n=${n#weights_}
  for k in 0 1 2 3 4; do
    out=$E/sel_${n}_s$k.json
    printf '%s\t%s\n' "$out" "$PY nt6aux.py evalint --weights $O/R402/weights_$n.npz --games 1000 --depth 1 --thr 0 --seed $((30000000 + 1000000*k)) --spawn-model $SP --save $out" >> $J
  done
done
for g in g2000000 g3000000 g4000000 g5000000 g6000000 final; do
  for k in 0 1 2 3 4; do
    out=$E/ctrl_${g}_s$k.json
    printf '%s\t%s\n' "$out" "$PY nt6.py evalint --weights $O/R401/weights_$g.npy --games 1000 --depth 1 --thr 0 --seed $((30000000 + 1000000*k)) --spawn-model $SP --save $out" >> $J
  done
done
log "selection evaluations start ($(wc -l < $J) jobs)"
$PY queue_evals.py --jobs $J --parallel 6 > /dev/null 2>> "$Q/R402_status.log"
log "selection evaluations end ($(grep -c 'rc=0' $Q/evals_R402_select.log) ok, $(grep -c 'rc=[1-9]' $Q/evals_R402_select.log) failed)"

stop_requested "confirmation evaluations"
$PY pick_best_ckpt.py >> "$Q/R402_status.log" 2>&1
C=$Q/evals_R402_confirm.txt
if [ -f $C ]; then
  log "confirmation evaluations start ($(wc -l < $C) jobs)"
  $PY queue_evals.py --jobs $C --parallel 6 > /dev/null 2>> "$Q/R402_status.log"
  log "confirmation evaluations end ($(grep -c 'rc=0' $Q/evals_R402_confirm.log) ok)"
fi
$PY summarize_aux_full.py > /dev/null 2>> "$Q/R402_status.log"
log "summary written to $O/plan_eval/R402_summary.md"
log "runner finished"
