"""nt6aux: nt6.py plus REDUNDANT auxiliary patterns (experiment 1 of IMPROVEMENT_PLAN.md,
research_log/13_plan_experiments.md). Main 4 six-cell patterns as in nt6.py, plus 7 auxiliary ones
(Jaskowski 2018, "redundant encoding"): straight lines of 4 (outer/inner row), 2x2 squares (corner, edge,
centre) and straight lines of 3 (outer/inner row), each with the 8 board symmetries (88 lookups instead
of 32). Auxiliary rows use only the first 16**4 entries of their table row; files are saved in a compact
.npz form (main rows + the used part of the auxiliary rows). nt6.py-format weights (.npy, 4 rows per
stage) load as "main rows + zero auxiliary rows", which gives exactly the same values.

Original nt6.py docstring follows.
Main experiments (R-series): afterstate TD learning with a 6-tuple network, numba-accelerated.

Network: 4 base 6-tuples x 8 board symmetries with SHARED weights (32 lookups per evaluation).
  base patterns (cell = 4*row + col): {0,1,2,3,4,5}, {4,5,6,7,8,9}, {0,1,2,4,5,6}, {4,5,6,8,9,10}
  (the widely used 4x6-tuple set of Yeh et al. 2016; 16^6 entries per pattern, float32 -> ~268 MB)
Learning: TD(0) on afterstates, greedy action argmax_a r + V(after_a), no exploration.
  --mode online   : update V(prev afterstate) after every move (as in ntuple_td.py)
  --mode backward : play the whole game, then update afterstates in reverse order
  --tc            : temporal-coherence adaptive per-weight learning rate (Beal & Smith; Jaskowski 2018)
  --init-value V  : optimistic initialisation, every weight = V / 32
  --alpha 0.005 or --alpha-schedule "0:0.005,100000:0.0025" (game index -> per-weight step size)
Rules: bitboard re-implementation, checked against rl2048.env by --selftest. Exponents are capped at 15
(two 32768 tiles do not merge here; the official env still plays correctly at evaluation).

Usage:
  python nt6.py --selftest
  python nt6.py train --id R100 --games 50000 --alpha 0.005 [--mode backward] [--tc] [--minutes 60]
                       [--threads 6]   # >1: several threads train ONE shared network (lock-free)
  python nt6.py evalint --weights PATH [--games 1000 --depth 0]      # fast internal evaluation (own engine)
  python nt6.py evalofficial --id R100 --weights PATH [--depth 0 --workers 6]   # official env, 100 games
"""
import argparse
import json
import queue
import sys
import threading
import time
from pathlib import Path

import numpy as np
from numba import njit

from eval_custom import RL2048, run_eval_parallel
from agents.base_agent import ActionResult

OUT_ROOT = RL2048 / "outputs" / "exp"
U = np.uint64

# ------------------------------------------------------------------ rule tables (built in Python)


def _build_tables():
    left = np.zeros(65536, np.uint64)
    right = np.zeros(65536, np.uint64)
    lsc = np.zeros(65536, np.int64)
    rsc = np.zeros(65536, np.int64)

    def rev(r):
        return ((r >> 12) & 0xF) | ((r >> 4) & 0xF0) | ((r << 4) & 0xF00) | ((r << 12) & 0xF000)

    lrow = [0] * 65536
    lscore = [0] * 65536
    for row in range(65536):
        vals = [(row >> (4 * i)) & 0xF for i in range(4)]
        vals = [v for v in vals if v]
        out, sc, i = [], 0, 0
        while i < len(vals):
            if i + 1 < len(vals) and vals[i] == vals[i + 1] and vals[i] < 15:
                out.append(vals[i] + 1)
                sc += 1 << (vals[i] + 1)
                i += 2
            else:
                out.append(vals[i])
                i += 1
        out += [0] * (4 - len(out))
        lrow[row] = out[0] | (out[1] << 4) | (out[2] << 8) | (out[3] << 12)
        lscore[row] = sc
    for row in range(65536):
        left[row], lsc[row] = lrow[row], lscore[row]
        right[row], rsc[row] = rev(lrow[rev(row)]), lscore[rev(row)]
    return left, right, lsc, rsc


LEFT, RIGHT, LSC, RSC = _build_tables()

MAIN_PATTERNS = [[0, 1, 2, 3, 4, 5], [4, 5, 6, 7, 8, 9], [0, 1, 2, 4, 5, 6], [4, 5, 6, 8, 9, 10]]
AUX_PATTERNS = [[0, 1, 2, 3], [4, 5, 6, 7],            # straight lines of 4 (outer row, inner row)
                [0, 1, 4, 5], [1, 2, 5, 6], [5, 6, 9, 10],  # 2x2 squares (corner, edge, centre)
                [0, 1, 2], [4, 5, 6]]                  # straight lines of 3 (outer row, inner row)
PATTERNS = MAIN_PATTERNS + AUX_PATTERNS
NMAIN = len(MAIN_PATTERNS)
NP_, NS, PL = len(PATTERNS), 8, 6
PLEN = np.array([len(p) for p in PATTERNS], np.int64)
NFEAT = NP_ * NS  # 88 lookups per evaluation
AUXW = 16 ** 4    # used width of an auxiliary table row


def _sym(cell, k):
    r, c = divmod(cell, 4)
    if k >= 4:
        c = 3 - c
    for _ in range(k % 4):
        r, c = c, 3 - r
    return 4 * r + c


_iso = np.array([[[_sym(c, k) for c in (p + [p[0]] * (PL - len(p)))] for k in range(NS)]
                 for p in PATTERNS])  # short patterns padded (padding never read: loops use PLEN)
assert all(len({tuple(sorted(_iso[p, k])) for k in range(NS)}) >= 1 for p in range(NP_))
SH = (4 * _iso).astype(np.uint64)              # bit shift of each pattern cell under each symmetry
KSH = (4 * np.arange(PL)).astype(np.uint64)    # nibble position inside the feature index
TABLE = 16 ** PL

F4 = U(0xF)
M16 = U(0xFFFF)
S12, S16, S24, S32, S48 = U(12), U(16), U(24), U(32), U(48)
MA1, MA2, MA3 = U(0xF0F00F0FF0F00F0F), U(0x0000F0F00000F0F0), U(0x0F0F00000F0F0000)
MB1, MB2, MB3 = U(0xFF00FF0000FF00FF), U(0x00FF00FF00000000), U(0x00000000FF00FF00)

# ------------------------------------------------------------------ numba kernels


@njit(cache=True)
def transpose(x):
    a1 = x & MA1
    a2 = x & MA2
    a3 = x & MA3
    a = a1 | (a2 << S12) | (a3 >> S12)
    b1 = a & MB1
    b2 = a & MB2
    b3 = a & MB3
    return b1 | (b2 >> S24) | (b3 << S24)


@njit(cache=True)
def move(b, a):
    """Env action ids: 0 up, 1 left, 2 right, 3 down -> (afterstate, score gain)."""
    x = b if (a == 1 or a == 2) else transpose(b)
    r0 = x & M16
    r1 = (x >> S16) & M16
    r2 = (x >> S32) & M16
    r3 = (x >> S48) & M16
    if a == 1 or a == 0:
        y = LEFT[r0] | (LEFT[r1] << S16) | (LEFT[r2] << S32) | (LEFT[r3] << S48)
        sc = LSC[r0] + LSC[r1] + LSC[r2] + LSC[r3]
    else:
        y = RIGHT[r0] | (RIGHT[r1] << S16) | (RIGHT[r2] << S32) | (RIGHT[r3] << S48)
        sc = RSC[r0] + RSC[r1] + RSC[r2] + RSC[r3]
    if a == 0 or a == 3:
        y = transpose(y)
    return y, sc


@njit(cache=True)
def seed_rng(s):
    np.random.seed(s)


@njit(cache=True)
def spawn(b):
    n = 0
    for i in range(16):
        if (b >> U(4 * i)) & F4 == U(0):
            n += 1
    k = int(np.random.random() * n)
    tile = U(2) if np.random.random() < 0.1 else U(1)
    for i in range(16):
        if (b >> U(4 * i)) & F4 == U(0):
            if k == 0:
                return b | (tile << U(4 * i))
            k -= 1
    return b


@njit(cache=True)
def max_exp(b):
    m = U(0)
    for i in range(16):
        v = (b >> U(4 * i)) & F4
        if v > m:
            m = v
    return int(m)


@njit(cache=True)
def _row0(W, b, stage_exp):
    """Multi-stage: W has NP rows per stage. 1 stage (4 rows) = original behaviour.
    2 stages (8 rows): afterstates whose max exponent >= stage_exp use rows 4..7."""
    if W.shape[0] == NP_:
        return 0
    return NP_ if max_exp(b) >= stage_exp else 0


@njit(cache=True)
def value(W, b, stage_exp):
    r0 = _row0(W, b, stage_exp)
    v = 0.0
    for p in range(SH.shape[0]):
        for s in range(SH.shape[1]):
            idx = U(0)
            for k in range(PLEN[p]):
                idx |= ((b >> SH[p, s, k]) & F4) << KSH[k]
            v += W[r0 + p, idx]
    return v


@njit(cache=True)
def update(W, b, u, stage_exp):
    r0 = _row0(W, b, stage_exp)
    for p in range(SH.shape[0]):
        for s in range(SH.shape[1]):
            idx = U(0)
            for k in range(PLEN[p]):
                idx |= ((b >> SH[p, s, k]) & F4) << KSH[k]
            W[r0 + p, idx] += u


@njit(cache=True)
def update_tc(W, E, A, b, delta, alpha, stage_exp):
    r0 = _row0(W, b, stage_exp)
    for p in range(SH.shape[0]):
        for s in range(SH.shape[1]):
            idx = U(0)
            for k in range(PLEN[p]):
                idx |= ((b >> SH[p, s, k]) & F4) << KSH[k]
            acc = A[r0 + p, idx]
            beta = abs(E[r0 + p, idx]) / acc if acc > 0 else 1.0
            W[r0 + p, idx] += alpha * beta * delta
            E[r0 + p, idx] += delta
            A[r0 + p, idx] += abs(delta)


@njit(cache=True)
def best_move(W, b, stage_exp):
    best_a, best_q, best_after, best_r, best_v = -1, 0.0, U(0), 0, 0.0
    for a in range(4):
        after, r = move(b, a)
        if after == b:
            continue
        v = value(W, after, stage_exp)
        if best_a < 0 or r + v > best_q:
            best_a, best_q, best_after, best_r, best_v = a, r + v, after, r, v
    return best_a, best_after, best_r, best_v


@njit(cache=True)
def _learn(W, E, A, b, delta, alpha, use_tc, stage_exp):
    if use_tc:
        update_tc(W, E, A, b, delta, alpha, stage_exp)
    else:
        update(W, b, alpha * delta, stage_exp)


@njit(cache=True)
def train_games(W, E, A, n_games, alpha, use_tc, backward, path, rew, out_score, out_exp, out_steps,
                stage_exp):
    for g in range(n_games):
        b = spawn(spawn(U(0)))
        score, steps = 0, 0
        if backward:
            T = 0
            while T < path.shape[0]:
                a, after, r, v = best_move(W, b, stage_exp)
                if a < 0:
                    break
                path[T] = after
                rew[T] = r
                T += 1
                score += r
                b = spawn(after)
            steps = T
            target = 0.0
            for t in range(T - 1, -1, -1):
                delta = target - value(W, path[t], stage_exp)
                _learn(W, E, A, path[t], delta, alpha, use_tc, stage_exp)
                target = rew[t] + value(W, path[t], stage_exp)
        else:
            has_prev, prev = False, U(0)
            while True:
                a, after, r, v = best_move(W, b, stage_exp)
                if a < 0:
                    if has_prev:
                        _learn(W, E, A, prev, 0.0 - value(W, prev, stage_exp), alpha, use_tc, stage_exp)
                    break
                if has_prev:
                    _learn(W, E, A, prev, r + v - value(W, prev, stage_exp), alpha, use_tc, stage_exp)
                prev, has_prev = after, True
                score += r
                steps += 1
                b = spawn(after)
        out_score[g], out_exp[g], out_steps[g] = score, max_exp(b), steps


@njit(cache=True, nogil=True)
def train_games_nogil(W, E, A, n_games, alpha, use_tc, backward, path, rew, out_score, out_exp, out_steps,
                      stage_exp):
    """Same as train_games, but releases the GIL so several Python threads can train the SAME W/E/A at
    once (lock-free shared weights, 'Hogwild' style). The numba RNG state is per OS thread."""
    train_games(W, E, A, n_games, alpha, use_tc, backward, path, rew, out_score, out_exp, out_steps,
                stage_exp)


@njit(cache=True)
def train_games_pool(W, E, A, n_games, alpha, use_tc, backward, path, rew, out_score, out_exp, out_steps,
                     stage_exp, pool_b, pool_s, frac, out_restart):
    """train_games (backward TD only) where each game starts, with probability `frac`, from a stored board
    pool_b[j] (whose game had already scored pool_s[j]) instead of an empty board (experiment 2,
    13_plan_experiments.md). With frac == 0 no extra random numbers are drawn, so the run is identical
    to train_games. out_restart[g] = 1 marks restarted games; their out_score includes pool_s[j]."""
    for g in range(n_games):
        restart = 0
        if frac > 0.0 and np.random.random() < frac:
            j = int(np.random.random() * pool_b.shape[0])
            b = pool_b[j]
            score = pool_s[j]
            restart = 1
        else:
            b = spawn(spawn(U(0)))
            score = 0
        T = 0
        while T < path.shape[0]:
            a, after, r, v = best_move(W, b, stage_exp)
            if a < 0:
                break
            path[T] = after
            rew[T] = r
            T += 1
            score += r
            b = spawn(after)
        target = 0.0
        for t in range(T - 1, -1, -1):
            delta = target - value(W, path[t], stage_exp)
            _learn(W, E, A, path[t], delta, alpha, use_tc, stage_exp)
            target = rew[t] + value(W, path[t], stage_exp)
        out_score[g], out_exp[g], out_steps[g], out_restart[g] = score, max_exp(b), T, restart


@njit(cache=True, nogil=True)
def train_games_pool_nogil(W, E, A, n_games, alpha, use_tc, backward, path, rew, out_score, out_exp,
                           out_steps, stage_exp, pool_b, pool_s, frac, out_restart):
    train_games_pool(W, E, A, n_games, alpha, use_tc, backward, path, rew, out_score, out_exp, out_steps,
                     stage_exp, pool_b, pool_s, frac, out_restart)


@njit(cache=True)
def chance_value(W, after, depth, prob, thr, stage_exp):
    """Expected value of an afterstate with `depth` chance layers of look-ahead (0 = learned V).
    Probability pruning: a branch whose path probability is below `thr` falls back to V (thr=0: full)."""
    if depth == 0 or prob < thr:
        return value(W, after, stage_exp)
    n = 0
    for i in range(16):
        if (after >> U(4 * i)) & F4 == U(0):
            n += 1
    if n == 0:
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
                    q = r + chance_value(W, nxt, depth - 1, prob * p / n, thr, stage_exp)
                    if not found or q > best:
                        best, found = q, True
                total += p * best
    return total / n


@njit(cache=True)
def choose(W, b, depth, thr, stage_exp):
    best_a, best_q = -1, 0.0
    for a in range(4):
        after, r = move(b, a)
        if after == b:
            continue
        q = r + chance_value(W, after, depth, 1.0, thr, stage_exp)
        if best_a < 0 or q > best_q:
            best_a, best_q = a, q
    return best_a


@njit(cache=True)
def eval_games(W, n_games, depth, thr, stage_exp, out_score, out_exp, out_steps):
    for g in range(n_games):
        b = spawn(spawn(U(0)))
        score, steps = 0, 0
        while True:
            a = choose(W, b, depth, thr, stage_exp)
            if a < 0:
                break
            after, r = move(b, a)
            score += r
            steps += 1
            b = spawn(after)
        out_score[g], out_exp[g], out_steps[g] = score, max_exp(b), steps


# ------------------------------------------------------------------ search with a LEARNED spawn model
# Model-based variant (research_log/10_model_based_search.md). Same search as chance_value / choose, but
# the tile distribution (tiles = exponents, tile_p) and the relative cell weights cell_w
# (P(cell i | set of empty cells) = w_i / sum of w over the empty cells) come from a model that was
# estimated from experience in the official environment (learn_spawn_model.py), not from the game rules.
# With tiles=[1,2], tile_p=[0.9,0.1], cell_w=1 the arithmetic is bit-identical to chance_value (tested).


@njit(cache=True)
def chance_value_m(W, after, depth, prob, thr, stage_exp, tiles, tile_p, cell_w):
    if depth == 0 or prob < thr:
        return value(W, after, stage_exp)
    wsum = 0.0
    for i in range(16):
        if (after >> U(4 * i)) & F4 == U(0):
            wsum += cell_w[i]
    if wsum == 0.0:
        return value(W, after, stage_exp)
    total = 0.0
    for i in range(16):
        if (after >> U(4 * i)) & F4 == U(0):
            w = cell_w[i]
            for k in range(tiles.shape[0]):
                pk = tile_p[k]
                b2 = after | (U(tiles[k]) << U(4 * i))
                best, found = 0.0, False
                for a in range(4):
                    nxt, r = move(b2, a)
                    if nxt == b2:
                        continue
                    q = r + chance_value_m(W, nxt, depth - 1, prob * pk * w / wsum, thr, stage_exp,
                                           tiles, tile_p, cell_w)
                    if not found or q > best:
                        best, found = q, True
                total += w * pk * best
    return total / wsum


@njit(cache=True)
def choose_m(W, b, depth, thr, stage_exp, tiles, tile_p, cell_w):
    best_a, best_q = -1, 0.0
    for a in range(4):
        after, r = move(b, a)
        if after == b:
            continue
        q = r + chance_value_m(W, after, depth, 1.0, thr, stage_exp, tiles, tile_p, cell_w)
        if best_a < 0 or q > best_q:
            best_a, best_q = a, q
    return best_a


@njit(cache=True)
def eval_games_m(W, n_games, depth, thr, stage_exp, tiles, tile_p, cell_w, out_score, out_exp, out_steps):
    """Decisions use the learned spawn model; the game itself still follows the true dynamics (spawn())."""
    for g in range(n_games):
        b = spawn(spawn(U(0)))
        score, steps = 0, 0
        while True:
            a = choose_m(W, b, depth, thr, stage_exp, tiles, tile_p, cell_w)
            if a < 0:
                break
            after, r = move(b, a)
            score += r
            steps += 1
            b = spawn(after)
        out_score[g], out_exp[g], out_steps[g] = score, max_exp(b), steps


def load_spawn_model(path):
    """(tiles, tile_p, cell_w) arrays from a spawn-model JSON written by learn_spawn_model.py."""
    m = json.loads(Path(path).read_text(encoding="utf-8"))
    tiles = np.array(m["tile_exponents"], np.int64)
    tile_p = np.array(m["tile_probs"], np.float64)
    cell_w = np.array(m["cell_weights"], np.float64)
    assert tiles.shape == tile_p.shape and cell_w.shape == (16,)
    return tiles, tile_p, cell_w


# ------------------------------------------------------------------ python helpers


def to_bb(board):
    b = 0
    for i, v in enumerate(np.asarray(board).reshape(-1)):
        v = int(v)
        if v:
            b |= (v.bit_length() - 1) << (4 * i)
    return U(b)


def from_bb(b):
    b = int(b)
    return np.array([(1 << ((b >> (4 * i)) & 0xF)) if (b >> (4 * i)) & 0xF else 0 for i in range(16)],
                    dtype=np.int64).reshape(4, 4)


def tile_stats(scores, exps):
    tiles = 1 << np.asarray(exps, dtype=np.int64)
    out = {"mean": float(np.mean(scores)), "std": float(np.std(scores, ddof=1)) if len(scores) > 1 else None}
    for t in (2048, 4096, 8192, 16384, 32768):
        out[f"r{t}"] = float(np.mean(tiles >= t))
    return out


def _rows(stages):
    main = [s * NP_ + p for s in range(stages) for p in range(NMAIN)]
    aux = [s * NP_ + p for s in range(stages) for p in range(NMAIN, NP_)]
    return main, aux


def save_compact(path, X):
    """Main rows in full + the used first 16**4 entries of each auxiliary row."""
    stages = X.shape[0] // NP_
    main, aux = _rows(stages)
    np.savez(path, main=X[main], aux=X[aux, :AUXW], stages=np.int64(stages))


def load_compact(path):
    z = np.load(path)
    stages = int(z["stages"])
    X = np.zeros((stages * NP_, TABLE), np.float32)
    main, aux = _rows(stages)
    X[main] = z["main"]
    X[aux, :AUXW] = z["aux"]
    return X


def expand_main(X4):
    """nt6.py-format array (4 rows per stage) -> this layout with zero auxiliary rows."""
    stages = X4.shape[0] // NMAIN
    assert X4.shape[0] == stages * NMAIN, X4.shape
    X = np.zeros((stages * NP_, TABLE), np.float32)
    X[_rows(stages)[0]] = X4
    return X


def load_weights(path):
    path = str(path)
    if path.endswith(".npz"):
        return load_compact(path)
    return expand_main(np.asarray(np.load(path, mmap_mode="r"), np.float32))


def new_weights(init_value=0.0, stages=1):
    W = np.zeros((stages * NP_, TABLE), np.float32)
    if init_value:
        W.fill(init_value / NFEAT)
    return W


def stage_exp_of(weights_path, default=13):
    cfg = Path(weights_path).parent / "config.json"
    if cfg.exists():
        return int(json.loads(cfg.read_text(encoding="utf-8")).get("stage_exp", default))
    return default


def parse_schedule(s, alpha):
    if not s:
        return [(0, alpha)]
    pts = sorted((int(k), float(v)) for k, v in (x.split(":") for x in s.split(",")))
    return pts


def alpha_at(sched, game):
    a = sched[0][1]
    for g, v in sched:
        if game >= g:
            a = v
    return a


def internal_eval(W, games=1000, depth=0, seed=10_000_000, thr=0.0, stage_exp=13, spawn_model=None):
    seed_rng(seed)
    sc = np.zeros(games, np.int64)
    ex = np.zeros(games, np.int64)
    st = np.zeros(games, np.int64)
    if spawn_model:
        eval_games_m(W, games, depth, thr, stage_exp, *load_spawn_model(spawn_model), sc, ex, st)
    else:
        eval_games(W, games, depth, thr, stage_exp, sc, ex, st)
    s = tile_stats(sc, ex)
    s["mean_steps"] = float(st.mean())
    s["games"] = games
    s["depth"] = depth
    s["thr"] = thr
    return s


# ------------------------------------------------------------------ official-environment agent


class NT6Agent:
    def __init__(self, weights, depth=0, thr=0.0, stage_exp=13, spawn_model=""):
        self.W = load_weights(weights)
        self.depth, self.thr, self.stage_exp = depth, thr, stage_exp
        self.m = load_spawn_model(spawn_model) if spawn_model else None

    def act(self, state, action_mask, training=False):
        if self.m is not None:
            a = choose_m(self.W, to_bb(state), self.depth, self.thr, self.stage_exp, *self.m)
        else:
            a = choose(self.W, to_bb(state), self.depth, self.thr, self.stage_exp)
        if a < 0 or not action_mask[a]:  # only possible if the capped bitboard disagrees (32768+32768)
            a = int(np.flatnonzero(action_mask)[0])
        return ActionResult(int(a))


def make_agent(weights, depth=0, thr=0.0, stage_exp=13, spawn_model=""):
    return NT6Agent(weights, depth, thr, stage_exp, spawn_model)


# ------------------------------------------------------------------ multi-threaded training


def thread_seed(seed, tid):
    """Thread 0 uses the run seed itself, so 1 thread reproduces the single-threaded run exactly."""
    return seed if tid == 0 else seed + 1_000_003 * tid


class MTTrainer:
    """Several Python threads train the SAME W/E/A arrays at once without locks (Hogwild style).

    Each worker claims a chunk of games, runs it in train_games_nogil (GIL released, own RNG stream and
    own path buffers) and puts the chunk statistics on a queue for the main thread, which does all
    logging and file writing. Two threads can occasionally update the same weight at the same moment;
    one of the two increments may then be lost. With 4 x 16^6 entries per stage this is rare.
    Not deterministic for threads > 1 (the interleaving of updates depends on timing)."""

    def __init__(self, W, E, A, threads, sched, use_tc, backward, stage_exp, seed, chunk, pool=None, frac=0.0):
        self.W, self.E, self.A = W, E, A
        self.pool, self.frac = pool, frac  # (boards, scores) for restarts from stored late boards
        self.threads, self.sched, self.use_tc, self.backward = threads, sched, use_tc, backward
        self.stage_exp, self.seed, self.chunk = stage_exp, seed, chunk
        self.lock = threading.Lock()
        self.idle = threading.Condition(self.lock)
        self.gate = threading.Event()
        self.gate.set()
        self.active = 0
        self.claimed = 0
        self.limit = 0
        self.deadline = None
        self.q = queue.Queue()
        self.errors = []
        self.workers = []

    def start(self, games, minutes):
        self.limit = games
        self.deadline = time.perf_counter() + minutes * 60 if minutes > 0 else None
        self.workers = [threading.Thread(target=self._worker, args=(t,), daemon=True)
                        for t in range(self.threads)]
        for w in self.workers:
            w.start()

    def _claim(self):
        while True:
            self.gate.wait()
            with self.lock:
                if self.claimed >= self.limit or (self.deadline and time.perf_counter() >= self.deadline):
                    return None
                if not self.gate.is_set():  # paused between wait() and taking the lock
                    continue
                n = min(self.chunk, self.limit - self.claimed)
                start = self.claimed
                self.claimed += n
                self.active += 1
                return start, n

    def _worker(self, tid):
        try:
            seed_rng(thread_seed(self.seed, tid))
            path = np.zeros(400_000, np.uint64)
            rew = np.zeros(400_000, np.int64)
            while True:
                job = self._claim()
                if job is None:
                    break
                start, n = job
                alpha = alpha_at(self.sched, start)
                sc, ex, st = (np.zeros(n, np.int64) for _ in range(3))
                flags = np.zeros(n, np.int64)
                try:
                    if self.pool is None:
                        train_games_nogil(self.W, self.E, self.A, n, alpha, self.use_tc, self.backward,
                                          path, rew, sc, ex, st, self.stage_exp)
                    else:
                        train_games_pool_nogil(self.W, self.E, self.A, n, alpha, self.use_tc, self.backward,
                                               path, rew, sc, ex, st, self.stage_exp, self.pool[0],
                                               self.pool[1], self.frac, flags)
                finally:
                    with self.lock:
                        self.active -= 1
                        self.idle.notify_all()
                if self.pool is None:
                    self.q.put((start, n, alpha, sc, ex, st))
                else:  # log statistics only for normal-start games; count every game's steps
                    keep = flags == 0
                    self.q.put((start, n, alpha, sc[keep], ex[keep], st[keep], int(st.sum()), int(flags.sum())))
        except BaseException as e:  # surface worker errors in the main thread
            self.errors.append((tid, repr(e)))
        finally:
            self.q.put(None)

    def results(self):
        """Yield finished chunks in completion order until every worker has stopped."""
        finished = 0
        while finished < self.threads:
            item = self.q.get()
            if item is None:
                finished += 1
                continue
            yield item
        for w in self.workers:
            w.join()
        if self.errors:
            raise RuntimeError(f"worker thread failed: {self.errors}")

    def pause(self):
        """Stop claiming new chunks and wait until no chunk is running (for a consistent snapshot)."""
        self.gate.clear()
        with self.lock:
            while self.active > 0:
                self.idle.wait()

    def resume(self):
        self.gate.set()


# ------------------------------------------------------------------ commands


def _log_progress(log, run_id, done, steps, el, alpha, sc, ex, st, threads=1):
    s = tile_stats(sc, ex)
    log.write(f"{done},{steps},{el:.1f},{alpha},{s['mean']:.1f},{s['r2048']:.4f},{s['r4096']:.4f},"
              f"{s['r8192']:.4f},{s['r16384']:.4f},{s['r32768']:.4f},{st.mean():.1f}\n")
    log.flush()
    tag = f" x{threads}thr" if threads > 1 else ""
    print(f"[{run_id}] games {done} steps {steps} t={el:.0f}s a={alpha:g} mean={s['mean']:.0f} "
          f"2048={s['r2048']:.0%} 4096={s['r4096']:.0%} 8192={s['r8192']:.0%} 16384={s['r16384']:.1%} "
          f"({steps / el:.0f} st/s{tag})", flush=True)


def _save_milestone(out, m, W, E, A, with_tc):
    """weights_g{m}.npy; with TC also ckpt_g{m}/tc_E.npy + tc_A.npy so --init-tc can resume from this checkpoint."""
    save_compact(out / f"weights_g{m}.npz", W)
    if with_tc:
        d = out / f"ckpt_g{m}"
        d.mkdir(exist_ok=True)
        save_compact(d / "tc_E.npz", E)
        save_compact(d / "tc_A.npz", A)


def cmd_train(a):
    out = OUT_ROOT / a.id
    out.mkdir(parents=True, exist_ok=False)
    sched = parse_schedule(a.alpha_schedule, a.alpha)
    if a.init:
        W = load_weights(a.init)  # nt6 .npy -> zero auxiliary rows; nt6aux .npz -> as saved
        assert W.shape[0] == a.stages * NP_, (W.shape, a.stages)
    else:
        W = new_weights(a.init_value, a.stages)
    E = np.zeros_like(W) if a.tc else np.zeros((1, 1), np.float32)
    A = np.zeros_like(W) if a.tc else np.zeros((1, 1), np.float32)
    if a.tc and a.init_tc:
        # continue TC with its accumulators (promoted to more stages the same way as W)
        d = Path(a.init_tc)
        if (d / "tc_E.npz").exists():
            E, A = load_compact(d / "tc_E.npz"), load_compact(d / "tc_A.npz")
        else:  # nt6.py accumulators: auxiliary rows start at 0 (TC rate factor 1 until they see errors)
            E = expand_main(np.load(d / "tc_E.npy").astype(np.float32))
            A = expand_main(np.load(d / "tc_A.npy").astype(np.float32))
    cfg = {"algorithm": "ntuple6_afterstate_td", "network": "4x6tuple+aux7(4line x2, 2x2 x3, 3line x2)_sym8", "encoding": "bitboard",
           "reward": "score", **{k: v for k, v in vars(a).items() if k not in ("cmd", "id")},
           "alpha_schedule_parsed": sched}
    (out / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    seed_rng(a.seed)
    path = np.zeros(400_000, np.uint64)
    rew = np.zeros(400_000, np.int64)
    log = (out / "train_log.csv").open("w", encoding="utf-8")
    log.write("games,env_steps,seconds,alpha,mean_score,r2048,r4096,r8192,r16384,r32768,mean_steps\n")
    milestones = {int(x) for x in a.save_at.split(",")} if a.save_at else set()
    pool, restarts = None, 0
    if a.start_pool:
        if a.threads <= 1 or a.mode != "backward":
            raise SystemExit("--start-pool needs --threads > 1 and --mode backward")
        z = np.load(a.start_pool)
        pool = (np.ascontiguousarray(z["boards"], dtype=np.uint64), np.ascontiguousarray(z["scores"], dtype=np.int64))
        print(f"[{a.id}] start pool {a.start_pool}: {len(pool[0])} boards, restart fraction {a.start_frac}", flush=True)
    t0, done, steps = time.perf_counter(), 0, 0
    if a.threads <= 1:
        while done < a.games and (a.minutes <= 0 or time.perf_counter() - t0 < a.minutes * 60):
            n = min(a.log_every, a.games - done)
            alpha = alpha_at(sched, done)
            sc, ex, st = (np.zeros(n, np.int64) for _ in range(3))
            train_games(W, E, A, n, alpha, a.tc, a.mode == "backward", path, rew, sc, ex, st, a.stage_exp)
            done += n
            steps += int(st.sum())
            _log_progress(log, a.id, done, steps, time.perf_counter() - t0, alpha, sc, ex, st)
            for m in sorted(milestones):
                if done - n < m <= done:
                    _save_milestone(out, m, W, E, A, a.tc and a.checkpoint_tc)
    else:
        # several threads share W/E/A; the main thread only collects chunk results, logs and saves
        mt = MTTrainer(W, E, A, a.threads, sched, a.tc, a.mode == "backward", a.stage_exp, a.seed, a.chunk,
                       pool=pool, frac=a.start_frac)
        mt.start(a.games, a.minutes)
        pend, next_log, alpha = [], a.log_every, sched[0][1]
        for item in mt.results():
            start, n, alpha, sc, ex, st = item[:6]
            done += n
            steps += item[6] if len(item) > 6 else int(st.sum())
            restarts += item[7] if len(item) > 7 else 0
            pend.append((sc, ex, st))
            if done >= next_log:
                cat = [np.concatenate(x) for x in zip(*pend)]
                _log_progress(log, a.id, done, steps, time.perf_counter() - t0, alpha, *cat, threads=a.threads)
                pend = []
                while next_log <= done:
                    next_log += a.log_every
            for m in sorted(milestones):
                if done - n < m <= done:
                    # snapshot between chunks; may include up to (threads - 1) chunks beyond m
                    mt.pause()
                    _save_milestone(out, m, W, E, A, a.tc and a.checkpoint_tc)
                    mt.resume()
        if pend:
            cat = [np.concatenate(x) for x in zip(*pend)]
            _log_progress(log, a.id, done, steps, time.perf_counter() - t0, alpha, *cat, threads=a.threads)
    el = time.perf_counter() - t0
    if not a.no_save_weights:
        save_compact(out / "weights_final.npz", W)
        if a.tc:  # keep TC accumulators so training can be resumed exactly (--init-tc)
            save_compact(out / "tc_E.npz", E)
            save_compact(out / "tc_A.npz", A)
    log.close()
    info = {"algorithm": cfg["algorithm"], "network": cfg["network"], "environment_steps": steps,
            "completed_episodes": done, "truncated_episodes": 0, "seconds": el, "steps_per_second": steps / el,
            "threads": a.threads, "restart_games": restarts,
            "train_log_note": ("train_log statistics cover normal-start games only" if a.start_pool else "")}
    if a.eval_games:
        info["internal_eval_greedy"] = internal_eval(W, a.eval_games, 0, stage_exp=a.stage_exp)
        print(f"[{a.id}] internal eval ({a.eval_games} games, greedy): {info['internal_eval_greedy']}", flush=True)
    (out / "run_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(f"[{a.id}] done: {done} games, {steps} steps, {el:.0f}s", flush=True)


def cmd_evalint(a):
    W = load_weights(a.weights)
    t0 = time.perf_counter()
    s = internal_eval(W, a.games, a.depth, a.seed, a.thr, stage_exp_of(a.weights), a.spawn_model or None)
    s["seconds"] = time.perf_counter() - t0
    s["spawn_model"] = a.spawn_model
    print(json.dumps(s))
    if a.save:
        Path(a.save).write_text(json.dumps(s, indent=2), encoding="utf-8")


def cmd_evalofficial(a):
    cfg_path = Path(a.weights).parent / "config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}
    se = stage_exp_of(a.weights)
    learned = bool(a.spawn_model) and a.depth > 0
    algo = cfg.get("algorithm", "ntuple6_afterstate_td") + (f"+expectimax{a.depth}" if a.depth else "")
    cfg.update({"weights": str(a.weights), "search_depth": a.depth, "search_prob_threshold": a.thr,
                "spawn_model": a.spawn_model, "algorithm": algo + ("_learnedspawn" if learned else "")})
    if a.depth == 0:
        note = "greedy afterstate policy (pure RL)"
    elif learned:
        note = (f"expectimax with {a.depth} chance layer(s), prob threshold {a.thr}, over learned V; tile-spawn "
                f"probabilities LEARNED from experience ({a.spawn_model}) (model-based RL + planning)")
    else:
        note = (f"expectimax with {a.depth} chance layer(s), prob threshold {a.thr}, "
                f"over learned V (RL + planning)")
    run_eval_parallel("nt6aux:make_agent", {"weights": str(a.weights), "depth": a.depth, "thr": a.thr,
                                         "stage_exp": se, "spawn_model": a.spawn_model},
                      f"nt6_{a.id}", OUT_ROOT / f"{a.id}_eval", episodes=a.episodes, workers=a.workers,
                      max_steps=a.max_steps, training_config=cfg, note=note)


def selftest():
    from env import move_board, Game2048
    rng = np.random.default_rng(0)
    for k in range(20000):
        board = np.where(rng.random((4, 4)) < 0.25, 0, 2 ** rng.integers(1, 15, size=(4, 4))).astype(np.int64)
        b = to_bb(board)
        assert np.array_equal(from_bb(b), board)
        for act in range(4):
            ref, ref_sc, _ = move_board(board, act)
            mine, sc = move(b, act)
            assert np.array_equal(from_bb(mine), ref) and sc == ref_sc, (k, act)
    env, prng, checked = Game2048(), np.random.default_rng(1), 0
    for g in range(30):
        s, info = env.reset(seed=500 + g)
        while True:
            b = to_bb(s)
            legal = [move(b, act)[0] != b for act in range(4)]
            assert legal == list(info["action_mask"])
            checked += 1
            s, _, term, trunc, info = env.step(int(prng.choice(np.flatnonzero(legal))))
            if term or trunc:
                break
    # symmetry invariance: with shared weights, V must be identical on all 8 symmetric boards
    W = (rng.standard_normal((NP_, TABLE)).astype(np.float32))
    for k in range(300):
        board = np.where(rng.random((4, 4)) < 0.3, 0, 2 ** rng.integers(1, 13, size=(4, 4))).astype(np.int64)
        vals = []
        for m in (board, board[:, ::-1]):
            for r in range(4):
                vals.append(value(W, to_bb(np.rot90(m, r).copy()), 13))
        assert max(vals) - min(vals) < 1e-3 * max(1.0, abs(vals[0])), vals
    # weight promotion: a 2-stage copy must give exactly the single-stage values on every board
    W2 = np.concatenate([W, W])
    for k in range(300):
        board = np.where(rng.random((4, 4)) < 0.3, 0, 2 ** rng.integers(1, 15, size=(4, 4))).astype(np.int64)
        b = to_bb(board)
        assert abs(value(W, b, 13) - value(W2, b, 13)) < 1e-6 * max(1.0, abs(value(W, b, 13)))
    # pruned search with threshold 0 must equal full search
    b = to_bb(np.array([[2, 4, 8, 16], [0, 2, 0, 4], [0, 0, 0, 2], [0, 0, 0, 0]]))
    assert abs(chance_value(W, b, 1, 1.0, 0.0, 13) - chance_value(W, b, 1, 1.0, 1e-12, 13)) < 1e-6
    # speed from scratch
    W = new_weights()
    E = A = np.zeros((1, 1), np.float32)
    path, rew = np.zeros(400_000, np.uint64), np.zeros(400_000, np.int64)
    sc, ex, st = (np.zeros(200, np.int64) for _ in range(3))
    seed_rng(0)
    train_games(W, E, A, 2, 0.005, False, False, path, rew, sc[:2], ex[:2], st[:2], 13)  # compile
    t0 = time.perf_counter()
    train_games(W, E, A, 200, 0.005, False, False, path, rew, sc, ex, st, 13)
    el = time.perf_counter() - t0
    print(f"selftest OK: 20000 boards x 4 moves match env.move_board; {checked} trajectory masks match; "
          f"V symmetric on 300 boards x 8 symmetries; 2-stage promotion exact; train speed "
          f"{st.sum() / el:.0f} steps/s (200 games from scratch, mean score {sc.mean():.0f})")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--selftest", action="store_true")
    sub = p.add_subparsers(dest="cmd")
    t = sub.add_parser("train")
    t.add_argument("--id", required=True)
    t.add_argument("--games", type=int, default=50000)
    t.add_argument("--minutes", type=float, default=0)
    t.add_argument("--alpha", type=float, default=0.005)
    t.add_argument("--alpha-schedule", default="")
    t.add_argument("--mode", choices=["online", "backward"], default="online")
    t.add_argument("--tc", action="store_true")
    t.add_argument("--init-value", type=float, default=0.0)
    t.add_argument("--init", default="")
    t.add_argument("--init-tc", default="", help="run folder holding tc_E.npy / tc_A.npy to resume TC")
    t.add_argument("--seed", type=int, default=1)
    t.add_argument("--log-every", type=int, default=1000)
    t.add_argument("--save-at", default="")
    t.add_argument("--eval-games", type=int, default=1000)
    t.add_argument("--stages", type=int, default=1, choices=[1, 2])
    t.add_argument("--stage-exp", type=int, default=13, help="2-stage split: max tile exponent (13 = 8192)")
    t.add_argument("--threads", type=int, default=1,
                   help=">1: that many threads train one shared network without locks (not deterministic)")
    t.add_argument("--chunk", type=int, default=100, help="games per work unit claimed by a thread")
    t.add_argument("--no-save-weights", action="store_true", help="benchmarks: do not write weight files")
    t.add_argument("--start-pool", default="", help="npz with boards/scores; a fraction of games starts there")
    t.add_argument("--start-frac", type=float, default=0.0, help="probability that a game starts from the pool")
    t.add_argument("--checkpoint-tc", action="store_true",
                   help="with --tc: also save TC accumulators at every --save-at checkpoint (ckpt_g<N>/)")
    e = sub.add_parser("evalint")
    e.add_argument("--weights", required=True)
    e.add_argument("--games", type=int, default=1000)
    e.add_argument("--depth", type=int, default=0)
    e.add_argument("--thr", type=float, default=0.0)
    e.add_argument("--seed", type=int, default=10_000_000)
    e.add_argument("--save", default="")
    e.add_argument("--spawn-model", default="", help="search uses this LEARNED spawn model (JSON) instead of 0.9/0.1")
    o = sub.add_parser("evalofficial")
    o.add_argument("--id", required=True)
    o.add_argument("--weights", required=True)
    o.add_argument("--depth", type=int, default=0)
    o.add_argument("--thr", type=float, default=0.0)
    o.add_argument("--episodes", type=int, default=100)
    o.add_argument("--workers", type=int, default=6)
    o.add_argument("--max-steps", type=int, default=20000,
                   help="official default 20000; strong agents can hit it (truncated -> evaluation incomplete)")
    o.add_argument("--spawn-model", default="", help="search uses this LEARNED spawn model (JSON) instead of 0.9/0.1")
    a = p.parse_args()
    if a.selftest:
        selftest()
    elif a.cmd == "train":
        cmd_train(a)
    elif a.cmd == "evalint":
        cmd_evalint(a)
    elif a.cmd == "evalofficial":
        cmd_evalofficial(a)
    else:
        p.print_help()


if __name__ == "__main__":
    main()
