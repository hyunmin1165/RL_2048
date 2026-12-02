"""Tests for experiment 2's start-pool training (nt6.train_games_pool).

1) frac = 0 must reproduce train_games exactly (same seed -> same outputs and bit-identical weights).
2) frac = 0.25 restarts about a quarter of the games from pool boards, scores include the pool score.

  python test_start_pool.py --pool ../../rl2048/outputs/exp/start_pool/pool_test.npz
"""
import argparse

import numpy as np

import nt6
from nt6 import new_weights, seed_rng, train_games, train_games_pool


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pool", required=True)
    a = p.parse_args()
    z = np.load(a.pool)
    pb, ps = z["boards"].astype(np.uint64), z["scores"].astype(np.int64)
    n = 300
    path, rew = np.zeros(400_000, np.uint64), np.zeros(400_000, np.int64)
    E = A = np.zeros((1, 1), np.float32)
    outs = []
    Ws = []
    for use_pool in (False, True):
        W = new_weights(0.0, 2)
        sc, ex, st, fl = (np.zeros(n, np.int64) for _ in range(4))
        seed_rng(4321)
        if use_pool:
            train_games_pool(W, E, A, n, 0.005, False, True, path, rew, sc, ex, st, 14, pb, ps, 0.0, fl)
        else:
            train_games(W, E, A, n, 0.005, False, True, path, rew, sc, ex, st, 14)
        outs.append((sc.copy(), ex.copy(), st.copy()))
        Ws.append(W)
    assert all(np.array_equal(x, y) for x, y in zip(outs[0], outs[1]))
    assert np.array_equal(Ws[0], Ws[1])
    print(f"1) frac=0 identical to train_games: {n} games, same scores/steps and bit-identical weights")
    del Ws

    W = new_weights(0.0, 2)
    m = 400
    sc, ex, st, fl = (np.zeros(m, np.int64) for _ in range(4))
    seed_rng(99)
    train_games_pool(W, E, A, m, 0.005, False, True, path, rew, sc, ex, st, 14, pb, ps, 0.25, fl)
    frac = fl.mean()
    assert 0.18 < frac < 0.32, frac
    assert (sc[fl == 1] >= ps.min()).all() and (ex[fl == 1] >= 14).all() and (st >= 0).all()
    print(f"2) frac=0.25: {int(fl.sum())}/{m} games restarted ({frac:.1%}); restarted games end with tile >= 16384 "
          f"and score >= pool minimum; mean steps normal {st[fl == 0].mean():.0f} vs restarted {st[fl == 1].mean():.0f}")
    print("test_start_pool OK")


if __name__ == "__main__":
    main()
