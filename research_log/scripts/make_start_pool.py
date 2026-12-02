"""Collect late-game start boards for experiment 2 (13_plan_experiments.md).

Plays greedy games of the given weights (our engine, true dynamics) and stores, for each game that gets
there, the FIRST board whose largest tile reaches 2**target_exp (default 16384), plus the score so far.

  python make_start_pool.py --weights ../../rl2048/outputs/exp/R401/weights_g2000000.npy \
      --boards 10000 --workers 6 --out ../../rl2048/outputs/exp/start_pool/pool16384_10k.npz
"""
import argparse
import json
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np
from numba import njit

import nt6
from nt6 import U, spawn, best_move, max_exp

SEED_START = 60_000_000


@njit(cache=True)
def collect(W, stage_exp, target_exp, out_b, out_s, cap):
    k, played = 0, 0
    while k < cap:
        b = spawn(spawn(U(0)))
        score = 0
        played += 1
        while True:
            if max_exp(b) >= target_exp:
                out_b[k] = b
                out_s[k] = score
                k += 1
                break
            a, after, r, v = best_move(W, b, stage_exp)
            if a < 0:
                break
            score += r
            b = spawn(after)
    return k, played


def _work(task):
    weights, seed, cap, target_exp = task
    W = np.asarray(np.load(weights, mmap_mode="r"))
    nt6.seed_rng(seed)
    out_b = np.zeros(cap, np.uint64)
    out_s = np.zeros(cap, np.int64)
    k, played = collect(W, nt6.stage_exp_of(weights), target_exp, out_b, out_s, cap)
    return out_b[:k], out_s[:k], played


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", required=True)
    p.add_argument("--boards", type=int, default=10000)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--target-exp", type=int, default=14)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    per = [a.boards // a.workers + (i < a.boards % a.workers) for i in range(a.workers)]
    t0 = time.perf_counter()
    with mp.get_context("spawn").Pool(a.workers) as pool:
        parts = pool.map(_work, [(a.weights, SEED_START + 1_000_003 * i, n, a.target_exp)
                                 for i, n in enumerate(per) if n])
    boards = np.concatenate([x[0] for x in parts])
    scores = np.concatenate([x[1] for x in parts])
    played = int(sum(x[2] for x in parts))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, boards=boards, scores=scores)
    meta = {"boards": int(len(boards)), "games_played": played, "reach_rate": len(boards) / played,
            "target_tile": 2 ** a.target_exp, "score_mean": float(scores.mean()), "score_min": int(scores.min()),
            "score_max": int(scores.max()), "weights": a.weights, "seed_start": SEED_START,
            "seconds": time.perf_counter() - t0}
    out.with_suffix(".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
