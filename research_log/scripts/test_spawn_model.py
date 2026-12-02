"""Regression test for the learned-spawn-model search (nt6.chance_value_m / choose_m / eval_games_m).

With the rule values (tiles 2/4 = 0.9/0.1, equal cell weights) the new search must give EXACTLY the
same values and moves as the original search, so that any difference later comes only from the
learned numbers. Uses real positions from greedy games of the given weights.

  python test_spawn_model.py --weights ../../rl2048/outputs/exp/R401/weights_g2000000.npy
"""
import argparse
import json
import tempfile
from pathlib import Path

import numpy as np

import nt6
from nt6 import U, move, chance_value, chance_value_m, choose, choose_m, internal_eval, stage_exp_of
from search_cost import sample_positions


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", required=True)
    a = p.parse_args()
    W = np.asarray(np.load(a.weights, mmap_mode="r"))
    se = stage_exp_of(a.weights)
    tiles, tile_p, cell_w = np.array([1, 2], np.int64), np.array([0.9, 0.1]), np.ones(16)
    nt6.seed_rng(123)
    buf = np.zeros(300, np.uint64)
    k = sample_positions(W, 3, 25, se, buf, 300)
    pos = buf[:k]
    checked = 0
    for depth, thr in ((1, 0.0), (2, 0.001)):
        for b in pos:
            for act in range(4):
                after, r = move(b, act)
                after = U(after)  # back to uint64 (a Python int above 2**63 would be typed as float64)
                if after == b:
                    continue
                v0 = chance_value(W, after, depth, 1.0, thr, se)
                v1 = chance_value_m(W, after, depth, 1.0, thr, se, tiles, tile_p, cell_w)
                assert v0 == v1, (depth, thr, int(b), act, v0, v1)
                checked += 1
            assert choose(W, b, depth, thr, se) == choose_m(W, b, depth, thr, se, tiles, tile_p, cell_w)
    print(f"1) chance values identical on {checked} afterstates ({k} positions, depth 1 full + depth 2 thr 0.001)")

    with tempfile.TemporaryDirectory() as d:
        rule = Path(d) / "rule_values.json"
        rule.write_text(json.dumps({"tile_exponents": [1, 2], "tile_probs": [0.9, 0.1],
                                    "cell_weights": [1.0] * 16}), encoding="utf-8")
        s0 = internal_eval(W, 60, 1, 4242, 0.0, se)
        s1 = internal_eval(W, 60, 1, 4242, 0.0, se, spawn_model=str(rule))
        assert s0 == s1, (s0, s1)
        print(f"2) internal eval (60 games, depth 1) identical through eval_games_m: mean {s0['mean']:.1f}")
        agent0 = nt6.NT6Agent(a.weights, depth=1, stage_exp=se)
        agent1 = nt6.NT6Agent(a.weights, depth=1, stage_exp=se, spawn_model=str(rule))
        mask = np.ones(4, bool)
        same = sum(agent0.act(nt6.from_bb(b), mask).action == agent1.act(nt6.from_bb(b), mask).action
                   for b in pos)
        assert same == len(pos)
        print(f"3) official-env agent picks the same move on all {len(pos)} positions")
    print("test_spawn_model OK")


if __name__ == "__main__":
    main()
