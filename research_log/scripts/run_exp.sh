#!/usr/bin/env bash
# Train with rl2048/train.py, then evaluate with rl2048/evaluate.py (100 episodes, seed 2026).
# usage: bash run_exp.sh ID CONFIG_JSON [extra train.py args...]
# outputs: rl2048/outputs/exp/ID, rl2048/outputs/exp/ID_eval, logs in rl2048/outputs/exp/logs/
set -u
ID=$1; CFG=$2; shift 2
CFG_WIN=$(cygpath -w "$(realpath "$CFG")")
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$HERE/../../rl2048"
PY="$ROOT/.venv/Scripts/python.exe"
cd "$ROOT"
mkdir -p outputs/exp/logs
start=$(date +%s)
"$PY" train.py --config "$CFG_WIN" --output "outputs/exp/$ID" "$@" > "outputs/exp/logs/$ID.train.log" 2>&1 \
  || { echo "[$ID] TRAIN FAILED (see outputs/exp/logs/$ID.train.log)"; exit 1; }
"$PY" evaluate.py --checkpoint "outputs/exp/$ID/final.pt" --output "outputs/exp/${ID}_eval" > "outputs/exp/logs/$ID.eval.log" 2>&1 \
  || { echo "[$ID] EVAL FAILED (see outputs/exp/logs/$ID.eval.log)"; exit 1; }
echo "[$ID] $(grep -E 'Mean score|>=512|>=1024' "outputs/exp/logs/$ID.eval.log" | tr '\n' ' ') ($(( $(date +%s) - start ))s)"
