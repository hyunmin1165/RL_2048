"""Experiment 3, steps 1-2 of IMPROVEMENT_PLAN.md: on the SAME positions, compare the moves chosen by
  depth 1 (full), depth 2 + pruning (thr 0.001), depth 2 without pruning (thr 0)
and the time per move. Positions come from greedy games of the given weights (our engine, true dynamics);
the search uses the LEARNED spawn model, as in the final model-based configuration.

  python depth2_positions.py --weights ../../rl2048/outputs/exp/R401/weights_g2000000.npy \
      --spawn-model ../../rl2048/outputs/exp/spawn_model/model_1000.json --save <json>
"""
import argparse
import json
import time

import numpy as np

import nt6
from nt6 import choose_m, load_spawn_model, max_exp, stage_exp_of
from search_cost import sample_positions


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", required=True)
    p.add_argument("--spawn-model", required=True)
    p.add_argument("--games", type=int, default=4)
    p.add_argument("--every", type=int, default=20)
    p.add_argument("--max-positions", type=int, default=3000)
    p.add_argument("--seed", type=int, default=77_000_000)
    p.add_argument("--save", default="")
    a = p.parse_args()
    W = np.asarray(np.load(a.weights, mmap_mode="r"))
    se = stage_exp_of(a.weights)
    m = load_spawn_model(a.spawn_model)
    nt6.seed_rng(a.seed)
    buf = np.zeros(a.max_positions, np.uint64)
    k = sample_positions(W, a.games, a.every, se, buf, a.max_positions)
    pos = buf[:k]
    configs = [("d1", 1, 0.0), ("d2_thr0.001", 2, 0.001), ("d2_full", 2, 0.0)]
    for _, d, t in configs:  # compile
        choose_m(W, pos[0], d, t, se, *m)
    moves = {c[0]: [] for c in configs}
    secs = {c[0]: [] for c in configs}
    late = []
    for b in pos:
        late.append(max_exp(b) >= 14)
        for name, d, t in configs:
            t0 = time.perf_counter()
            moves[name].append(choose_m(W, b, d, t, se, *m))
            secs[name].append(time.perf_counter() - t0)
    late = np.array(late)
    mv = {n: np.array(v) for n, v in moves.items()}
    sc = {n: np.array(v) for n, v in secs.items()}

    def summary(mask):
        n = int(mask.sum())
        out = {"positions": n}
        for x, y in (("d1", "d2_thr0.001"), ("d2_thr0.001", "d2_full"), ("d1", "d2_full")):
            out[f"same_move_{x}_vs_{y}"] = float(np.mean(mv[x][mask] == mv[y][mask])) if n else None
        for name in sc:
            out[f"ms_per_move_{name}_mean"] = 1000 * float(sc[name][mask].mean()) if n else None
            out[f"ms_per_move_{name}_max"] = 1000 * float(sc[name][mask].max()) if n else None
        return out

    res = {"all": summary(np.ones(len(pos), bool)), "late_max_tile_ge_16384": summary(late),
           "early_max_tile_lt_16384": summary(~late), "games": a.games, "every": a.every, "seed": a.seed,
           "weights": a.weights, "spawn_model": a.spawn_model}
    print(json.dumps(res, indent=1))
    if a.save:
        with open(a.save, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
