#!/usr/bin/env bash
# Speed benchmark for the multi-threaded trainer (T900-T905). Run from research_log/scripts with an idle CPU.
# Realistic load: continue the trained R300 network (TC with its saved accumulators), backward TD,
# 90 s per thread count, no weight files written. Steady-state speed is read from train_log.csv.
PY=../../rl2048/.venv/Scripts/python.exe
O=../../rl2048/outputs/exp
L=$O/logs
INIT="--init $O/R300/weights_final.npy --init-tc $O/R300"
COMMON="--games 100000000 --minutes 1.5 --alpha 0.0025 --tc --mode backward --seed 5 --log-every 500 --eval-games 0 --no-save-weights"
i=0
for T in 1 2 4 6 8 12; do
  ID=T90$i
  $PY nt6.py train --id $ID $INIT $COMMON --threads $T > $L/$ID.log 2>&1
  echo "$ID threads=$T done"
  i=$((i + 1))
done
