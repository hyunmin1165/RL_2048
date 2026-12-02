"""Scout C6xx: Cross-Entropy Method (CEM) policy search — no gradients, no TD, no value learning.

Policy: one-step greedy over afterstates with a LINEAR evaluation of hand-crafted features
  value(a) = w . phi(score_gain_a, afterstate_a)
CEM samples weight vectors from a Gaussian, plays a few games with each, keeps the elite fraction,
refits mean/std (+ decaying extra noise, Szita & Lorincz 2006 style), repeats.

Features (per row/column via 65536-entry lookup tables on the bitboard):
  score_gain/100, empty/4, merges/2 (adjacent equal tiles), non-monotonicity/100 (exponent^2 based),
  sum of exponent^3 /1000, max tile in a corner (0/1)

Training games use seeds 100000+ (disjoint from evaluation seeds 2026..2125).
Usage: python scout_cem.py ID [--gens 25 --pop 40 --elite 8 --games 5 --workers 4]
"""
import argparse
import json
import multiprocessing as mp
import random
import time

import numpy as np

from ntuple_td import move, spawn, transpose, to_bitboard, OUT_ROOT
from agents.base_agent import ActionResult

FEATURES = ["score_gain", "empty", "merges", "non_monotonicity", "sum_pow3", "max_in_corner"]
SCALE = np.array([100.0, 4.0, 2.0, 100.0, 1000.0, 1.0])


def _tables():
    E, M, MONO, SP, MX = ([0] * 65536 for _ in range(5))
    for row in range(65536):
        e = [(row >> (4 * i)) & 0xF for i in range(4)]
        E[row] = sum(1 for x in e if x == 0)
        nz = [x for x in e if x]
        M[row] = sum(1 for i in range(len(nz) - 1) if nz[i] == nz[i + 1])
        left = right = 0
        for i in range(3):
            a, b = e[i] ** 2, e[i + 1] ** 2
            if a > b:
                left += a - b
            else:
                right += b - a
        MONO[row] = min(left, right)
        SP[row] = sum(x ** 3 for x in e)
        MX[row] = max(e)
    return E, M, MONO, SP, MX


E, M, MONO, SP, MX = _tables()


def phi(b, gain):
    t = transpose(b)
    rows = (b & 0xFFFF, (b >> 16) & 0xFFFF, (b >> 32) & 0xFFFF, (b >> 48) & 0xFFFF)
    cols = (t & 0xFFFF, (t >> 16) & 0xFFFF, (t >> 32) & 0xFFFF, (t >> 48) & 0xFFFF)
    mx = max(MX[r] for r in rows)
    corner = 1.0 if mx in ((b & 0xF), (b >> 12) & 0xF, (b >> 48) & 0xF, (b >> 60) & 0xF) else 0.0
    return (gain / 100.0,
            sum(E[r] for r in rows) / 4.0,
            (sum(M[r] for r in rows) + sum(M[c] for c in cols)) / 2.0,
            (sum(MONO[r] for r in rows) + sum(MONO[c] for c in cols)) / 100.0,
            sum(SP[r] for r in rows) / 1000.0,
            corner)


def choose(b, w, legal=None):
    best = None
    for a in range(4):
        if legal is not None and not legal[a]:
            continue
        after, r = move(b, a)
        if after == b:
            continue
        f = phi(after, r)
        v = sum(wi * fi for wi, fi in zip(w, f))
        if best is None or v > best[1]:
            best = (a, v, after, r)
    return best


def play(w, seed):
    rng = random.Random(seed)
    b, score = spawn(spawn(0, rng), rng), 0
    while True:
        best = choose(b, w)
        if best is None:
            return score
        score += best[3]
        b = spawn(best[2], rng)


def fitness(task):
    w, seeds = task
    return float(np.mean([play(w, s) for s in seeds]))


class CEMAgent:
    def __init__(self, w):
        self.w = list(w)

    def act(self, state, action_mask, training=False):
        return ActionResult(choose(to_bitboard(state), self.w, action_mask)[0])


def make(w):
    return CEMAgent(w)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("id")
    p.add_argument("--gens", type=int, default=25)
    p.add_argument("--pop", type=int, default=40)
    p.add_argument("--elite", type=int, default=8)
    p.add_argument("--games", type=int, default=5)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    out = OUT_ROOT / a.id
    out.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(a.seed)
    d = len(FEATURES)
    mu, sigma = np.zeros(d), np.ones(d)
    log = (out / "cem_log.csv").open("w", encoding="utf-8")
    log.write("gen,seconds,pop_mean,elite_mean,best," + ",".join(f"mu_{f}" for f in FEATURES) + "\n")
    t0 = time.perf_counter()
    with mp.get_context("spawn").Pool(a.workers) as pool:
        for gen in range(a.gens):
            W = mu + sigma * rng.standard_normal((a.pop, d))
            seeds = [100000 + gen * 100 + i for i in range(a.games)]  # common random numbers per generation
            fit = np.array(pool.map(fitness, [(list(w), seeds) for w in W]))
            elite = W[np.argsort(fit)[-a.elite:]]
            mu = elite.mean(0)
            extra = 0.3 * max(0.0, 1.0 - gen / (0.7 * a.gens))
            sigma = elite.std(0) + extra
            line = (f"{gen},{time.perf_counter() - t0:.1f},{fit.mean():.0f},"
                    f"{np.sort(fit)[-a.elite:].mean():.0f},{fit.max():.0f}," + ",".join(f"{m:.4f}" for m in mu))
            log.write(line + "\n")
            log.flush()
            print(f"[{a.id}] gen {gen} t={time.perf_counter() - t0:.0f}s pop_mean={fit.mean():.0f} "
                  f"elite_mean={np.sort(fit)[-a.elite:].mean():.0f} best={fit.max():.0f} "
                  f"mu={np.round(mu, 2).tolist()}", flush=True)
    log.close()
    cfg = {"algorithm": "cem_linear_heuristic", "network": "linear_6_features", "encoding": "handcrafted",
           "reward": "score", "features": FEATURES, "weights": mu.tolist(), "gens": a.gens, "pop": a.pop,
           "elite": a.elite, "games_per_candidate": a.games}
    (out / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    elapsed = time.perf_counter() - t0
    (out / "run_info.json").write_text(json.dumps({
        "algorithm": cfg["algorithm"], "network": cfg["network"], "environment_steps": None,
        "completed_episodes": a.gens * a.pop * a.games, "truncated_episodes": 0,
        "seconds": elapsed}, indent=2), encoding="utf-8")
    from eval_custom import run_eval
    run_eval(CEMAgent(mu), f"cem_{a.id}", OUT_ROOT / f"{a.id}_eval", training_config=cfg,
             note="greedy afterstate with CEM-tuned linear heuristic (mean weights)")


if __name__ == "__main__":
    main()
