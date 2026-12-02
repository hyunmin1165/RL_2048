"""Scout X8xx: learning from a planner — one round of Expert Iteration (the core loop of AlphaZero).

Question: can a network learn a strong policy from SEARCH alone, with no RL value learning and no
pre-trained teacher? The expert is the no-learning Monte Carlo rollout planner (M500 setting: K=30, L=40,
24,126 points but ~14 ms per move). The apprentice is the wide CNN from I702 (fast at play time).
Data: several processes play planner games for a wall-clock budget (seeds 700000+).

Usage: python scout_exit.py ID [--minutes 10 --workers 6 --rollouts 30 --depth 40]
"""
import argparse
import multiprocessing as mp
import random
import time

import numpy as np
import torch

from ntuple_td import move, spawn, OUT_ROOT
from fastvec import exps
from scout_mc_rollout import MCRollout
from scout_bc import fit_and_eval


def play_worker(task):
    seed, minutes, K, L = task
    rng, planner = random.Random(seed), MCRollout(K, L, seed + 1)
    X, M, Y, G, scores = [], [], [], [], []
    t0, g = time.perf_counter(), 0
    while time.perf_counter() - t0 < minutes * 60:
        b, score = spawn(spawn(0, rng), rng), 0
        while True:
            legal = [move(b, a)[0] != b for a in range(4)]
            if not any(legal):
                break
            a = planner.best_action_b(b, legal)
            X.append(exps(b))
            M.append(legal)
            Y.append(a)
            G.append(g)
            after, r = move(b, a)
            score += r
            b = spawn(after, rng)
        scores.append(score)
        g += 1
    return X, M, Y, G, scores


def main():
    p = argparse.ArgumentParser()
    p.add_argument("id")
    p.add_argument("--minutes", type=float, default=10)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--rollouts", type=int, default=30)
    p.add_argument("--depth", type=int, default=40)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--net-depth", type=int, default=128)
    p.add_argument("--net-hidden", type=int, default=512)
    p.add_argument("--threads", type=int, default=3)
    a = p.parse_args()
    torch.manual_seed(0)
    torch.set_num_threads(a.threads)
    out = OUT_ROOT / a.id
    out.mkdir(parents=True, exist_ok=False)
    t0 = time.perf_counter()
    tasks = [(700000 + w * 1000, a.minutes, a.rollouts, a.depth) for w in range(a.workers)]
    with mp.get_context("spawn").Pool(a.workers) as pool:
        parts = pool.map(play_worker, tasks)
    X, M, Y, G, scores, offset = [], [], [], [], [], 0
    for x, m, y, g, s in parts:
        X += x
        M += m
        Y += y
        G += [gi + offset for gi in g]
        scores += s
        offset += len(s)
    print(f"[{a.id}] planner data: {len(Y)} samples from {len(scores)} games "
          f"(planner mean score {np.mean(scores):.0f}) in {time.perf_counter() - t0:.0f}s", flush=True)
    fit_and_eval(a.id, out, np.array(X, np.int64), np.array(M, bool), np.array(Y, np.int64),
                 np.array(G), scores, t0, a.epochs, 512, 1e-3, a.net_depth, a.net_hidden,
                 {"teacher": f"mc_rollout_planner K={a.rollouts} L={a.depth} (no learning)",
                  "teacher_games": len(scores), "data_minutes": a.minutes, "data_workers": a.workers})


if __name__ == "__main__":
    main()
