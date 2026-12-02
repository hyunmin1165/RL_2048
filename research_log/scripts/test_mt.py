"""Correctness checks for the multi-threaded trainer in nt6.py (MTTrainer / train_games_nogil).

  python test_mt.py

1. 1 thread through MTTrainer == the single-threaded train_games loop, bit for bit (W, E, A, stats),
   for TC/plain x backward/online. Proves the new driver does not change the algorithm.
2. 6 threads: every game index is claimed exactly once, the game count is exact, no NaN/inf in W/E/A,
   pause() really stops all workers (weights do not change while paused), errors in a worker surface.
"""
import time

import numpy as np

import nt6
from nt6 import MTTrainer, NP_, TABLE, parse_schedule, seed_rng, train_games, alpha_at


def small_weights(tc):
    W = np.zeros((NP_, TABLE), np.float32)
    E = np.zeros_like(W) if tc else np.zeros((1, 1), np.float32)
    A = np.zeros_like(W) if tc else np.zeros((1, 1), np.float32)
    return W, E, A


def run_single(games, chunk, tc, backward, seed, alpha=0.01):
    W, E, A = small_weights(tc)
    sched = parse_schedule("", alpha)
    seed_rng(seed)
    path, rew = np.zeros(400_000, np.uint64), np.zeros(400_000, np.int64)
    done, scores = 0, []
    while done < games:
        n = min(chunk, games - done)
        sc, ex, st = (np.zeros(n, np.int64) for _ in range(3))
        train_games(W, E, A, n, alpha_at(sched, done), tc, backward, path, rew, sc, ex, st, 13)
        scores.append(sc)
        done += n
    return W, E, A, np.concatenate(scores)


def run_mt(games, chunk, tc, backward, seed, threads, alpha=0.01):
    W, E, A = small_weights(tc)
    mt = MTTrainer(W, E, A, threads, parse_schedule("", alpha), tc, backward, 13, seed, chunk)
    mt.start(games, 0)
    got = sorted(((start, n, sc) for start, n, _, sc, _, _ in mt.results()), key=lambda x: x[0])
    return W, E, A, got


def test_equivalence():
    for tc in (True, False):
        for backward in (True, False):
            W1, E1, A1, s1 = run_single(300, 50, tc, backward, seed=7)
            W2, E2, A2, got = run_mt(300, 50, tc, backward, seed=7, threads=1)
            s2 = np.concatenate([sc for _, _, sc in got])
            same = (np.array_equal(W1, W2) and np.array_equal(E1, E2) and np.array_equal(A1, A2)
                    and np.array_equal(s1, s2))
            print(f"  1 thread == single loop  tc={tc!s:5} backward={backward!s:5}: {same} "
                  f"(mean score {s1.mean():.0f}, nonzero weights {np.count_nonzero(W1)})")
            assert same


def test_multithread():
    games, chunk, threads = 3000, 40, 6
    t0 = time.perf_counter()
    W, E, A, got = run_mt(games, chunk, True, True, seed=11, threads=threads)
    el = time.perf_counter() - t0
    starts = [s for s, _, _ in got]
    covered = np.zeros(games, bool)
    for s, n, sc in got:
        assert not covered[s:s + n].any(), "game index claimed twice"
        covered[s:s + n] = True
        assert len(sc) == n and (sc > 0).all()
    assert covered.all(), "some game index never ran"
    assert sum(n for _, n, _ in got) == games and len(set(starts)) == len(starts)
    for name, X in (("W", W), ("E", E), ("A", A)):
        assert np.isfinite(X).all(), f"non-finite values in {name}"
    assert (A >= 0).all(), "TC accumulator A must stay non-negative"
    sc = np.concatenate([x for _, _, x in got])
    print(f"  6 threads: {games} games, every index exactly once, W/E/A finite, A>=0; "
          f"mean score {sc.mean():.0f}, {el:.1f}s")


def test_pause_and_errors():
    W, E, A = small_weights(True)
    mt = MTTrainer(W, E, A, 6, parse_schedule("", 0.01), True, True, 13, 3, 20)
    mt.start(10_000_000, 0)
    time.sleep(1.0)
    mt.pause()
    snap = W.copy()
    time.sleep(1.0)
    frozen = np.array_equal(snap, W)
    mt.resume()
    time.sleep(0.5)
    moved = not np.array_equal(snap, W)
    mt.limit = 0  # stop: no new chunk can be claimed
    n_chunks = sum(1 for _ in mt.results())
    print(f"  pause(): weights frozen while paused = {frozen}, training resumes after resume() = {moved}, "
          f"{n_chunks} chunks then clean stop")
    assert frozen and moved

    # an error inside a worker must reach the main thread instead of hanging.
    # (Use a type error: a wrongly SHAPED array would not raise - numba has no bounds checks, so it
    #  reads/writes out of bounds and the process segfaults. That happened in the first version of this test.)
    bad = MTTrainer(None, E, A, 2, parse_schedule("", 0.01), True, True, 13, 3, 5)
    bad.start(100, 0)
    try:
        for _ in bad.results():
            pass
        raise AssertionError("worker error was swallowed")
    except RuntimeError as e:
        print(f"  worker error surfaces in main thread: {str(e)[:90]}...")


if __name__ == "__main__":
    print("[test_mt] equivalence")
    test_equivalence()
    print("[test_mt] multi-thread bookkeeping")
    test_multithread()
    print("[test_mt] pause / errors")
    test_pause_and_errors()
    print("[test_mt] ALL OK")
