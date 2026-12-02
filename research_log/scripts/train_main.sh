#!/usr/bin/env bash
# Standard launcher for MAIN training runs from now on (decided 2026-11-23, see 09_multithread.md):
#   6 threads sharing one network, no core pinning, normal priority.
# All other arguments pass through to `nt6.py train`, e.g.
#   bash train_main.sh --id R400 --init ../../rl2048/outputs/exp/R302/weights_final.npy \
#        --init-tc ../../rl2048/outputs/exp/R302 --stages 2 --stage-exp 14 --tc --alpha 0.0025 \
#        --mode backward --minutes 120 --games 100000000 --log-every 5000 --eval-games 1000
# nt6.py itself keeps --threads 1 as its default so that the R1xx-R3xx commands in 08 reproduce exactly.
cd "$(dirname "$0")" || exit 1
exec ../../rl2048/.venv/Scripts/python.exe nt6.py train --threads 6 "$@"
