"""How does expectimax cost grow with depth? (for the GPU question, 09_multithread.md)

Plays greedy games with a trained network, samples positions along each game, and for every depth
counts the leaf evaluations V(afterstate) one move decision needs (= 32 table lookups each) and the
time per move on ONE CPU core. Same search as nt6.choose / nt6.chance_value, plus a leaf counter.

  python search_cost.py --weights ../../rl2048/outputs/exp/R302/weights_final.npy
"""
import argparse
import json
import time

import numpy as np
from numba import njit

import nt6
from nt6 import F4, U, move, spawn, best_move, seed_rng, value, stage_exp_of


@njit(cache=True)
def chance_count(W, after, depth, prob, thr, stage_exp, cnt):
    if depth == 0 or prob < thr:
        cnt[0] += 1
        return value(W, after, stage_exp)
    n = 0
    for i in range(16):
        if (after >> U(4 * i)) & F4 == U(0):
            n += 1
    if n == 0:
        cnt[0] += 1
        return value(W, after, stage_exp)
    total = 0.0
    for i in range(16):
        if (after >> U(4 * i)) & F4 == U(0):
            for t in range(2):
                tile, p = (U(1), 0.9) if t == 0 else (U(2), 0.1)
                b2 = after | (tile << U(4 * i))
                best, found = 0.0, False
                for a in range(4):
                    nxt, r = move(b2, a)
                    if nxt == b2:
                        continue
                    cnt[1] += 1  # inner max nodes (move generation work)
                    q = r + chance_count(W, nxt, depth - 1, prob * p / n, thr, stage_exp, cnt)
                    if not found or q > best:
                        best, found = q, True
                total += p * best
    return total / n


@njit(cache=True)
def choose_count(W, b, depth, thr, stage_exp, cnt):
    best_a, best_q = -1, 0.0
    for a in range(4):
        after, r = move(b, a)
        if after == b:
            continue
        q = r + chance_count(W, after, depth, 1.0, thr, stage_exp, cnt)
        if best_a < 0 or q > best_q:
            best_a, best_q = a, q
    return best_a


@njit(cache=True)
def sample_positions(W, n_games, every, stage_exp, out, cap):
    k = 0
    for g in range(n_games):
        b = spawn(spawn(U(0)))
        t = 0
        while True:
            a, after, r, v = best_move(W, b, stage_exp)
            if a < 0:
                break
            if t % every == 0 and k < cap:
                out[k] = b
                k += 1
            b = spawn(after)
            t += 1
    return k


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", required=True)
    p.add_argument("--games", type=int, default=3)
    p.add_argument("--every", type=int, default=100)
    p.add_argument("--depths", default="1:0,2:0.001,3:0.001,4:0.001")
    p.add_argument("--max-positions", type=int, default=200)
    p.add_argument("--save", default="")
    a = p.parse_args()
    W = np.asarray(np.load(a.weights, mmap_mode="r"))
    se = stage_exp_of(a.weights)
    seed_rng(2026)
    buf = np.zeros(a.max_positions, np.uint64)
    k = sample_positions(W, a.games, a.every, se, buf, a.max_positions)
    pos = buf[:k]
    cnt = np.zeros(2, np.int64)
    choose_count(W, pos[0], 1, 0.0, se, cnt)  # compile
    rows = []
    for spec in a.depths.split(","):
        d, thr = int(spec.split(":")[0]), float(spec.split(":")[1])
        leaves, inner, t = [], [], []
        for b in pos:
            cnt[:] = 0
            t0 = time.perf_counter()
            choose_count(W, b, d, thr, se, cnt)
            t.append(time.perf_counter() - t0)
            leaves.append(cnt[0])
            inner.append(cnt[1])
        leaves, t = np.array(leaves), np.array(t)
        row = {"depth": d, "thr": thr, "positions": int(k), "leaves_mean": float(leaves.mean()),
               "leaves_median": float(np.median(leaves)), "leaves_max": int(leaves.max()),
               "inner_nodes_mean": float(np.mean(inner)), "ms_per_move_mean": 1000 * float(t.mean()),
               "ms_per_move_max": 1000 * float(t.max()),
               "ns_per_leaf": 1e9 * float(t.sum()) / max(1, int(leaves.sum()))}
        rows.append(row)
        print(json.dumps(row), flush=True)
    if a.save:
        with open(a.save, "w", encoding="utf-8") as f:
            json.dump(rows, f, indent=2)


if __name__ == "__main__":
    main()
