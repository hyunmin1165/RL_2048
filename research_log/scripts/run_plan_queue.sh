#!/usr/bin/env bash
# Unattended queue for the remaining IMPROVEMENT_PLAN.md experiments (research_log/13_plan_experiments.md).
# Runs on its own (started detached from Claude), writes progress to rl2048/outputs/exp/plan_queue/status.log.
# Safe to start again: finished steps are skipped (marker files), finished eval outputs are skipped.
#   1. wait until the depth-2 evaluation (12_depth2_search.md) has written its 6 result files
#   2. R402 = experiment 1: R401g2M + auxiliary 3/4-cell patterns (nt6aux.py), TC alpha 0.001, 6 threads, 360 min
#   3. start pool: 10,000 boards where 16384 first appears (greedy games of R401g2M)
#   4. R403 = experiment 2: R401g2M, 25% of games start from the pool (nt6.py), TC alpha 0.001, 6 threads, 240 min
#   5. evaluations of every checkpoint (greedy 10k + depth-1 5k with the learned spawn model), incl. control R401
#   6. summary table -> rl2048/outputs/exp/plan_eval/summary.md
cd "$(dirname "$0")" || exit 1
PY=../../rl2048/.venv/Scripts/python.exe
O=../../rl2048/outputs/exp
Q=$O/plan_queue
mkdir -p "$Q" "$O/logs"
log() { echo "$(date '+%Y-%m-%d %H:%M:%S') $*" | tee -a "$Q/status.log"; }
step_done() { [ -f "$Q/done_$1" ]; }
mark() { date '+%Y-%m-%d %H:%M:%S' > "$Q/done_$1"; }

log "queue started (pid $$)"

# 1. wait for the depth-2 evaluation (at most 6 hours)
if ! step_done wait_d2; then
  for i in $(seq 1 360); do
    n=$(ls $O/evalint_d2/R401g2M_learned_d2_s*.json 2>/dev/null | wc -l)
    [ "$n" -ge 6 ] && break
    sleep 60
  done
  log "depth-2 evaluation files: $(ls $O/evalint_d2/R401g2M_learned_d2_s*.json 2>/dev/null | wc -l)/6"
  mark wait_d2
fi

run_train() {  # $1 = id, rest = command
  local id=$1; shift
  if step_done "train_$id"; then log "$id already finished, skip"; return; fi
  if [ -d "$O/$id" ] && [ ! -f "$O/$id/run_info.json" ]; then
    log "$id folder exists without run_info.json (interrupted run) -> NOT restarting automatically; see 13_plan_experiments.md"
    return
  fi
  log "$id training start: $*"
  "$@" > "$O/logs/$id.log" 2>&1
  local rc=$?
  log "$id training end rc=$rc ($(tail -n 1 $O/logs/$id.log))"
  [ $rc -eq 0 ] && mark "train_$id"
}

SAVE402=$(seq -s, 500000 500000 6000000)
SAVE403=$(seq -s, 500000 500000 10000000)

# 2. experiment 1
run_train R402 $PY nt6aux.py train --threads 6 --id R402 --init $O/R401/weights_g2000000.npy \
  --init-tc $O/R401/ckpt_g2000000 --stages 2 --stage-exp 14 --tc --alpha 0.001 --mode backward --seed 12 \
  --minutes 360 --games 100000000 --log-every 20000 --save-at $SAVE402 --checkpoint-tc --eval-games 1000

# 3. start pool
if [ ! -f $O/start_pool/pool16384_10k.npz ]; then
  log "start pool: generating 10,000 boards"
  $PY make_start_pool.py --weights $O/R401/weights_g2000000.npy --boards 10000 --workers 6 \
    --out $O/start_pool/pool16384_10k.npz > $O/logs/start_pool.log 2>&1
  log "start pool done rc=$? ($(grep -o '"reach_rate": [0-9.]*' $O/start_pool/pool16384_10k.json))"
fi

# 4. experiment 2
run_train R403 $PY nt6.py train --threads 6 --id R403 --init $O/R401/weights_g2000000.npy \
  --init-tc $O/R401/ckpt_g2000000 --stages 2 --stage-exp 14 --tc --alpha 0.001 --mode backward --seed 13 \
  --minutes 240 --games 100000000 --log-every 20000 --save-at $SAVE403 --checkpoint-tc \
  --start-pool $O/start_pool/pool16384_10k.npz --start-frac 0.25 --eval-games 1000

# 5. evaluations (resumable: finished outputs are skipped)
log "evaluations start"
$PY make_plan_eval_jobs.py --run R401 --script nt6.py --only g2000000,g3000000,g4000000,g5000000,g6000000,final >> "$Q/status.log" 2>&1
[ -d $O/R402 ] && $PY make_plan_eval_jobs.py --run R402 --script nt6aux.py >> "$Q/status.log" 2>&1
[ -d $O/R403 ] && $PY make_plan_eval_jobs.py --run R403 --script nt6.py >> "$Q/status.log" 2>&1
for r in R401 R402 R403; do
  [ -f "$Q/evals_$r.txt" ] || continue
  log "evaluations $r: $(wc -l < $Q/evals_$r.txt) jobs"
  $PY queue_evals.py --jobs "$Q/evals_$r.txt" --parallel 6 >> "$Q/status.log" 2>&1
done
log "evaluations end"

# 6. summary
$PY summarize_plan_runs.py > /dev/null 2>> "$Q/status.log"
log "summary written to $O/plan_eval/summary.md"
log "queue finished"
mark queue
