"""Tests for nt6aux (experiment 1: auxiliary 3/4-cell patterns).

1) With zero auxiliary rows, nt6aux gives EXACTLY nt6's values and moves (greedy and depth-1 search).
2) With random auxiliary weights, V is identical on all 8 symmetric boards.
3) Compact save/load round trip is exact; auxiliary indexes stay below 16**4.

  python test_aux.py --weights ../../rl2048/outputs/exp/R401/weights_g2000000.npy
"""
import argparse
import os
import tempfile

import numpy as np

import nt6
import nt6aux
from search_cost import sample_positions


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", required=True)
    a = p.parse_args()
    W4 = np.asarray(np.load(a.weights, mmap_mode="r"))
    se = nt6.stage_exp_of(a.weights)
    WA = nt6aux.load_weights(a.weights)
    assert WA.shape == (2 * nt6aux.NP_, nt6aux.TABLE)
    nt6.seed_rng(5)
    buf = np.zeros(400, np.uint64)
    k = sample_positions(W4, 3, 20, se, buf, 400)
    pos = buf[:k]
    for b in pos:
        assert nt6.value(W4, b, se) == nt6aux.value(WA, b, se)
        assert nt6.best_move(W4, b, se)[0] == nt6aux.best_move(WA, b, se)[0]
        assert nt6.choose(W4, b, 1, 0.0, se) == nt6aux.choose(WA, b, 1, 0.0, se)
    print(f"1) zero auxiliary rows: values, greedy moves and depth-1 moves identical to nt6 on {k} positions")

    rng = np.random.default_rng(0)
    main, aux = nt6aux._rows(2)
    WR = WA.copy()
    WR[aux, :nt6aux.AUXW] = rng.standard_normal((len(aux), nt6aux.AUXW)).astype(np.float32)
    for b in pos[:200]:
        board = nt6.from_bb(b)
        vals = []
        for m in (board, board[:, ::-1]):
            for r in range(4):
                vals.append(nt6aux.value(WR, nt6.to_bb(np.rot90(m, r).copy()), se))
        assert max(vals) - min(vals) < 1e-3 * max(1.0, abs(vals[0])), vals
    print("2) random auxiliary weights: V identical on 8 symmetries (200 positions)")

    with tempfile.TemporaryDirectory() as d:
        f = os.path.join(d, "w.npz")
        nt6aux.save_compact(f, WR)
        back = nt6aux.load_compact(f)
        assert np.array_equal(back, WR)
        size = os.path.getsize(f) / 1e6
    assert int(nt6aux.PLEN.max()) == 6 and int(nt6aux.PLEN[nt6aux.NMAIN:].max()) <= 4
    print(f"3) compact save/load exact ({size:.0f} MB on disk vs {WR.nbytes / 1e6:.0f} MB in memory); "
          f"auxiliary patterns have <= 4 cells -> index < 16**4")
    print("test_aux OK")


if __name__ == "__main__":
    main()
