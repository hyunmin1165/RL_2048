#!/usr/bin/env bash
# 30-minute "taste" runs of IMPROVEMENT_PLAN.md experiments 1 and 2 (user: about 1 hour in total, just to
# see whether they look promising). Started detached from Claude; progress in plan_queue/taste_status.log.
#   1. start pool (10,000 boards where 16384 first appears), if missing
#   2. R402t: R401g2M + auxiliary patterns (nt6aux.py), 30 min, 6 threads
#   3. R403t: R401g2M, 25% restarts from the pool (nt6.py), 30 min, 6 threads
#   4. evaluations of the final weights: greedy 10k + depth-1 5k (learned spawn model), 6 in parallel
#   5. summary -> rl2048/outputs/exp/plan_eval/taste_summary.md
cd "$(dirname "$0")" || exit 1
PY=../../rl2048/.venv/Scripts/python.exe
O=../../rl2048/outputs/exp
Q=$O/plan_queue
mkdir -p "$Q" "$O/logs" "$O/plan_eval/taste"
log() { echo "$(date '+%Y-%m-%d %H:%M:%S') $*" | tee -a "$Q/taste_status.log"; }
log "taste runs started (pid $$)"

if [ ! -f $O/start_pool/pool16384_10k.npz ]; then
  log "start pool: generating 10,000 boards"
  $PY make_start_pool.py --weights $O/R401/weights_g2000000.npy --boards 10000 --workers 6 \
    --out $O/start_pool/pool16384_10k.npz > $O/logs/start_pool.log 2>&1
  log "start pool done rc=$? ($(grep -o '"reach_rate": [0-9.]*' $O/start_pool/pool16384_10k.json))"
fi

COMMON="--init $O/R401/weights_g2000000.npy --init-tc $O/R401/ckpt_g2000000 --stages 2 --stage-exp 14 --tc --alpha 0.001 --mode backward --minutes 30 --games 100000000 --log-every 20000 --eval-games 0 --threads 6"

if [ ! -f $O/R402t/run_info.json ]; then
  log "R402t start (auxiliary patterns, 30 min)"
  $PY nt6aux.py train --id R402t $COMMON --seed 12 --save-at 100000,200000,300000 > $O/logs/R402t.log 2>&1
  log "R402t end rc=$? ($(tail -n 1 $O/logs/R402t.log))"
fi
if [ ! -f $O/R403t/run_info.json ]; then
  log "R403t start (25% restarts from 16384 boards, 30 min)"
  $PY nt6.py train --id R403t $COMMON --seed 13 --save-at 250000,500000,750000 \
    --start-pool $O/start_pool/pool16384_10k.npz --start-frac 0.25 > $O/logs/R403t.log 2>&1
  log "R403t end rc=$? ($(tail -n 1 $O/logs/R403t.log))"
fi

J=$Q/evals_taste.txt
SP=$O/spawn_model/model_1000.json
E=$O/plan_eval/taste
: > $J
for spec in "R402t:nt6aux.py:weights_final.npz" "R403t:nt6.py:weights_final.npy"; do
  IFS=: read run script wf <<< "$spec"
  [ -f $O/$run/$wf ] || continue
  printf '%s\t%s\n' "$E/${run}_greedy10k.json" "$PY $script evalint --weights $O/$run/$wf --games 10000 --seed 10000000 --save $E/${run}_greedy10k.json" >> $J
  for k in 0 1 2 3 4; do
    printf '%s\t%s\n' "$E/${run}_d1_s$k.json" "$PY $script evalint --weights $O/$run/$wf --games 1000 --depth 1 --thr 0 --seed $((30000000 + 1000000*k)) --spawn-model $SP --save $E/${run}_d1_s$k.json" >> $J
  done
done
log "evaluations start ($(wc -l < $J) jobs)"
$PY queue_evals.py --jobs $J --parallel 6 >> "$Q/taste_status.log" 2>&1
log "evaluations end"
$PY summarize_taste.py > /dev/null 2>> "$Q/taste_status.log"
log "summary written to $O/plan_eval/taste_summary.md"
log "taste runs finished"
