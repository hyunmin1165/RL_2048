"""Learn the tile-spawn model of 2048 from EXPERIENCE in the official environment (model-based RL).

Plays games in rl2048's Game2048 with our pure-RL agent (greedy afterstate policy, no search) and
records, for every move, where the new tile appeared and its value. Only observations are used: the new
tile is the cell that is empty right after the (deterministic) slide but filled in the next observation.
Nothing is read from the environment's internals (no RNG, no spawn code).

Model (structure assumed, numbers learned from the data):
  - after every legal move, exactly one new tile appears in an empty cell      (checked on the data)
  - its value has probability p(value)                                          (learned: counts)
  - its cell i, given the set S of empty cells, has probability w_i / sum_{j in S} w_j   (learned: w_i)
w_i = (#tiles that appeared in cell i) / (expected # if all cells had equal weight = sum over moves of
1/|S| for the moves with i in S), scaled to mean 1. w_i = 1 everywhere means "uniform over empty cells";
a chi-square test reports whether the data are consistent with that.

  python learn_spawn_model.py --weights ../../rl2048/outputs/exp/R401/weights_g2000000.npy \
      --games 1000 --workers 6 --out ../../rl2048/outputs/exp/spawn_model/model_1000.json
"""
import argparse
import json
import math
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np

SEED_START = 900_000  # far from the official evaluation seeds 2026-2125


def _play(task):
    weights, seeds, max_steps = task
    import nt6  # sets up the rl2048 import path (via eval_custom)
    from env import Game2048, move_board

    agent = nt6.NT6Agent(weights, depth=0, stage_exp=nt6.stage_exp_of(weights))
    env = Game2048(max_steps=max_steps)
    per_game = []
    for s in seeds:
        landed = np.zeros(16, np.int64)
        expected = np.zeros(16, np.float64)
        four_in_cell = np.zeros(16, np.int64)
        values = {}
        moves = anomalies = 0
        state, info = env.reset(seed=int(s))
        while True:
            a = agent.act(state, info["action_mask"]).action
            after = move_board(state, a)[0]
            state, _, term, trunc, info = env.step(a)
            moves += 1
            empty = (after == 0).reshape(-1)
            changed = (state != after).reshape(-1)
            new = np.flatnonzero(changed)
            if len(new) != 1 or not empty[new[0]]:
                anomalies += 1
            else:
                i = int(new[0])
                v = int(state.reshape(-1)[i])
                values[v] = values.get(v, 0) + 1
                landed[i] += 1
                expected += empty / empty.sum()
                if v == 4:
                    four_in_cell[i] += 1
            if term or trunc:
                break
        per_game.append({"seed": int(s), "moves": moves, "anomalies": anomalies, "values": values,
                         "landed": landed, "expected": expected, "four_in_cell": four_in_cell})
    return per_game


def chi2_sf(x, df):
    """P(chi2_df >= x) via the regularized upper incomplete gamma function (no scipy in the venv)."""
    a, z = df / 2.0, x / 2.0
    if z <= 0:
        return 1.0
    if z < a + 1:  # series for the lower function
        term = total = 1.0 / a
        k = a
        for _ in range(10000):
            k += 1
            term *= z / k
            total += term
            if abs(term) < abs(total) * 1e-15:
                break
        return 1.0 - total * math.exp(-z + a * math.log(z) - math.lgamma(a))
    b, c, d = z + 1 - a, 1e300, 1.0 / (z + 1 - a)  # continued fraction for the upper function
    h = d
    for i in range(1, 10000):
        an = -i * (i - a)
        b += 2
        d = an * d + b
        d = 1e-300 if abs(d) < 1e-300 else d
        c = b + an / c
        c = 1e-300 if abs(c) < 1e-300 else c
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1) < 1e-15:
            break
    return math.exp(-z + a * math.log(z) - math.lgamma(a)) * h


def estimate(games):
    values, landed, expected, four = {}, np.zeros(16, np.int64), np.zeros(16), np.zeros(16, np.int64)
    moves = anomalies = 0
    for g in games:
        for v, c in g["values"].items():
            values[v] = values.get(v, 0) + c
        landed += g["landed"]
        expected += g["expected"]
        four += g["four_in_cell"]
        moves += g["moves"]
        anomalies += g["anomalies"]
    n = sum(values.values())
    vals = sorted(values)
    probs = [values[v] / n for v in vals]
    w = landed / expected
    w = w / w.mean()
    chi2 = float(((landed - expected) ** 2 / expected).sum())
    p4 = values.get(4, 0) / n
    se = math.sqrt(p4 * (1 - p4) / n)
    return {
        "tile_values": vals, "tile_exponents": [int(v).bit_length() - 1 for v in vals], "tile_probs": probs,
        "cell_weights": [float(x) for x in w],
        "games": len(games), "moves": moves, "spawns_observed": n, "anomalies": anomalies,
        "counts": {str(v): values[v] for v in vals},
        "p4": p4, "p4_se": se, "p4_ci95": [p4 - 1.96 * se, p4 + 1.96 * se],
        "uniform_cell_test": {"chi2": chi2, "df": 15, "p_value": chi2_sf(chi2, 15)},
        "cell_weight_range": [float(w.min()), float(w.max())],
        "p4_by_cell": [float(four[i] / landed[i]) if landed[i] else None for i in range(16)],
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", required=True)
    p.add_argument("--games", type=int, default=1000)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--max-steps", type=int, default=50000)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    seeds = np.arange(SEED_START, SEED_START + a.games)
    chunks = [c for c in np.array_split(seeds, a.workers) if len(c)]
    t0 = time.perf_counter()
    with mp.get_context("spawn").Pool(len(chunks)) as pool:
        parts = pool.map(_play, [(a.weights, c, a.max_steps) for c in chunks])
    games = sorted((g for part in parts for g in part), key=lambda g: g["seed"])
    el = time.perf_counter() - t0
    model = estimate(games)
    model.update({"seconds": el, "seed_start": SEED_START, "weights": a.weights,
                  "policy": "greedy afterstate policy of the given weights (pure RL, no search)",
                  "environment": "rl2048 env.Game2048 (official), observations only"})
    conv = []
    for k in (10, 30, 100, 300, 1000, 3000, 10000):
        if k <= len(games):
            e = estimate(games[:k])
            conv.append({"games": k, "spawns": e["spawns_observed"], "p4": e["p4"], "p4_se": e["p4_se"],
                         "cell_weight_range": e["cell_weight_range"],
                         "uniform_p_value": e["uniform_cell_test"]["p_value"]})
    model["convergence"] = conv
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(model, indent=2), encoding="utf-8")
    show = {k: model[k] for k in ("games", "moves", "spawns_observed", "anomalies", "counts", "p4", "p4_ci95",
                                  "uniform_cell_test", "cell_weight_range", "seconds")}
    print(json.dumps(show, indent=1))
    for c in conv:
        print(c)


if __name__ == "__main__":
    main()
