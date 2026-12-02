"""Prototype N3xx: TD(0) afterstate learning with an n-tuple network.

Idea (Szubert & Jaskowski 2014, "Temporal Difference Learning of N-Tuple Networks for the Game 2048"):
  one 2048 move = deterministic slide (-> afterstate) + random tile spawn.
  Learn V(afterstate) with TD(0); act greedily: argmax_a  r(s,a) + V(afterstate(s,a)).
  The spawn randomness is outside the value target's decision, so no exploration is needed.

Network: a sum of lookup tables. Each "tuple" reads 4 cells (16 exponents each -> 65536 entries).
  17 tuples = 4 rows + 4 columns + 9 2x2 squares (no weight sharing).

Training uses a fast bitboard re-implementation of the rules (verified against rl2048.env.move_board
by --selftest). Evaluation uses the OFFICIAL rl2048 environment through eval_custom.run_eval.

Usage:
  python ntuple_td.py --selftest
  python ntuple_td.py --id N300 --games 5000 --alpha 0.0025
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np

from eval_custom import run_eval, RL2048
from agents.base_agent import ActionResult

OUT_ROOT = RL2048 / "outputs" / "exp"

# ---------------------------------------------------------------- bitboard rules
# cell (r, c) exponent stored at nibble 4*(4r + c). Row r = 16-bit chunk r; low nibble = leftmost cell.


def _rev(row):
    return ((row >> 12) & 0xF) | ((row >> 4) & 0xF0) | ((row << 4) & 0xF00) | ((row << 12) & 0xF000)


def _build_tables():
    left, lscore = [0] * 65536, [0] * 65536
    for row in range(65536):
        cells = [(row >> (4 * i)) & 0xF for i in range(4)]
        vals = [c for c in cells if c]
        out, score, i = [], 0, 0
        while i < len(vals):
            if i + 1 < len(vals) and vals[i] == vals[i + 1] and vals[i] < 15:
                out.append(vals[i] + 1)
                score += 1 << (vals[i] + 1)
                i += 2
            else:
                out.append(vals[i])
                i += 1
        out += [0] * (4 - len(out))
        left[row] = out[0] | (out[1] << 4) | (out[2] << 8) | (out[3] << 12)
        lscore[row] = score
    right = [_rev(left[_rev(r)]) for r in range(65536)]
    rscore = [lscore[_rev(r)] for r in range(65536)]
    return left, lscore, right, rscore


LEFT, LSCORE, RIGHT, RSCORE = _build_tables()


def transpose(x):
    a1 = x & 0xF0F00F0FF0F00F0F
    a2 = x & 0x0000F0F00000F0F0
    a3 = x & 0x0F0F00000F0F0000
    a = a1 | (a2 << 12) | (a3 >> 12)
    b1 = a & 0xFF00FF0000FF00FF
    b2 = a & 0x00FF00FF00000000
    b3 = a & 0x00000000FF00FF00
    return b1 | (b2 >> 24) | (b3 << 24)


def move(b, action):
    """Env action ids: 0 up, 1 left, 2 right, 3 down. Returns (afterstate, score_gain)."""
    if action == 1 or action == 2:
        t, s = (LEFT, LSCORE) if action == 1 else (RIGHT, RSCORE)
        r0, r1, r2, r3 = b & 0xFFFF, (b >> 16) & 0xFFFF, (b >> 32) & 0xFFFF, (b >> 48) & 0xFFFF
        return (t[r0] | (t[r1] << 16) | (t[r2] << 32) | (t[r3] << 48),
                s[r0] + s[r1] + s[r2] + s[r3])
    x = transpose(b)
    t, s = (LEFT, LSCORE) if action == 0 else (RIGHT, RSCORE)
    r0, r1, r2, r3 = x & 0xFFFF, (x >> 16) & 0xFFFF, (x >> 32) & 0xFFFF, (x >> 48) & 0xFFFF
    y = t[r0] | (t[r1] << 16) | (t[r2] << 32) | (t[r3] << 48)
    return transpose(y), s[r0] + s[r1] + s[r2] + s[r3]


def to_bitboard(board):
    b = 0
    for idx, v in enumerate(np.asarray(board).reshape(-1)):
        v = int(v)
        if v:
            b |= (v.bit_length() - 1) << (4 * idx)
    return b


def to_array(b):
    return np.array([(1 << ((b >> (4 * i)) & 0xF)) if (b >> (4 * i)) & 0xF else 0
                     for i in range(16)], dtype=np.int64).reshape(4, 4)


def spawn(b, rng):
    empty = [i for i in range(16) if not (b >> (4 * i)) & 0xF]
    i = empty[rng.randrange(len(empty))]
    return b | ((2 if rng.random() < 0.1 else 1) << (4 * i))


# ---------------------------------------------------------------- n-tuple value function
SQUARES = [(r, c) for r in range(3) for c in range(3)]
N_TUPLES = 4 + 4 + len(SQUARES)


def features(b):
    t = transpose(b)
    f = [b & 0xFFFF, (b >> 16) & 0xFFFF, (b >> 32) & 0xFFFF, (b >> 48) & 0xFFFF,
         t & 0xFFFF, (t >> 16) & 0xFFFF, (t >> 32) & 0xFFFF, (t >> 48) & 0xFFFF]
    for r, c in SQUARES:
        sh = 16 * r + 4 * c
        f.append(((b >> sh) & 0xFF) | (((b >> (sh + 16)) & 0xFF) << 8))
    return f


class NTupleValue:
    def __init__(self):
        self.w = [[0.0] * 65536 for _ in range(N_TUPLES)]

    def value_f(self, f):
        w = self.w
        return sum(w[k][f[k]] for k in range(N_TUPLES))

    def update_f(self, f, delta):
        w = self.w
        for k in range(N_TUPLES):
            w[k][f[k]] += delta

    def best_action(self, b, legal=None):
        """Greedy afterstate choice. Returns (action, afterstate, reward, features, value) or None."""
        best = None
        for a in range(4):
            if legal is not None and not legal[a]:
                continue
            after, r = move(b, a)
            if after == b:
                continue
            f = features(after)
            q = r + self.value_f(f)
            if best is None or q > best[4] + best[2]:
                best = (a, after, r, f, q - r)
        return best

    def save(self, path):
        np.save(path, np.array(self.w, dtype=np.float32))

    def load(self, path):
        self.w = np.load(path).astype(np.float64).tolist()
        return self


class NTupleAgent:
    """Adapter for rl2048's evaluate_agent: act(state, mask) -> ActionResult."""
    def __init__(self, value):
        self.value = value

    def act(self, state, action_mask, training=False):
        best = self.value.best_action(to_bitboard(state), legal=action_mask)
        if best is None:
            raise ValueError("no legal action (bitboard rules disagree with env)")
        return ActionResult(best[0])


# ---------------------------------------------------------------- training
def train(args):
    rng = random.Random(args.seed)
    V = NTupleValue()
    if args.init:
        V.load(args.init)
        print(f"[{args.id}] initialized weights from {args.init}")
    out = OUT_ROOT / args.id
    out.mkdir(parents=True, exist_ok=False)
    log_f = (out / "train_log.csv").open("w", encoding="utf-8")
    log_f.write("games,env_steps,seconds,mean_score_last,rate_2048_last,rate_1024_last,max_tile_last\n")
    recent, steps, t0 = [], 0, time.perf_counter()
    alpha = args.alpha
    for game in range(1, args.games + 1):
        b = spawn(spawn(0, rng), rng)
        score, prev_f = 0, None
        while True:
            best = V.best_action(b)
            if best is None:
                if prev_f is not None:  # terminal: target 0
                    V.update_f(prev_f, alpha * (0.0 - V.value_f(prev_f)))
                break
            a, after, r, f, v_after = best
            if prev_f is not None:
                V.update_f(prev_f, alpha * (r + v_after - V.value_f(prev_f)))
            prev_f = f
            score += r
            steps += 1
            b = spawn(after, rng)
        max_tile = 1 << max((b >> (4 * i)) & 0xF for i in range(16))
        recent.append((score, max_tile))
        if game % args.log_every == 0 or game == args.games:
            sc = [s for s, _ in recent]
            mt = [m for _, m in recent]
            line = (f"{game},{steps},{time.perf_counter() - t0:.1f},{np.mean(sc):.1f},"
                    f"{np.mean(np.array(mt) >= 2048):.3f},{np.mean(np.array(mt) >= 1024):.3f},{max(mt)}")
            log_f.write(line + "\n")
            log_f.flush()
            print(f"[{args.id}] games {game} steps {steps} t={time.perf_counter() - t0:.0f}s "
                  f"mean(last {len(recent)})={np.mean(sc):.0f} 1024={np.mean(np.array(mt) >= 1024):.0%} "
                  f"2048={np.mean(np.array(mt) >= 2048):.0%} max={max(mt)}", flush=True)
            recent = []
        if args.checkpoint_every and game % args.checkpoint_every == 0 and game != args.games:
            V.save(out / f"weights_game{game}.npy")
    elapsed = time.perf_counter() - t0
    V.save(out / "weights_final.npy")
    log_f.close()
    cfg = {"algorithm": "ntuple_td_afterstate", "network": f"ntuple_{N_TUPLES}x4",
           "encoding": "bitboard_exponents", "reward": "score", "alpha": alpha,
           "games": args.games, "seed": args.seed, "init": args.init}
    (out / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    (out / "run_info.json").write_text(json.dumps({
        "algorithm": cfg["algorithm"], "network": cfg["network"], "environment_steps": steps,
        "completed_episodes": args.games, "truncated_episodes": 0, "seconds": elapsed,
        "steps_per_second": steps / elapsed}, indent=2), encoding="utf-8")
    print(f"[{args.id}] done: {args.games} games, {steps} steps, {elapsed:.0f}s ({steps / elapsed:.0f} steps/s)")
    run_eval(NTupleAgent(V), f"ntuple_{args.id}", OUT_ROOT / f"{args.id}_eval", training_config=cfg,
             note="greedy afterstate argmax r + V(afterstate) over env legal actions")


# ---------------------------------------------------------------- self test against the official rules
def selftest(n=20000):
    from env import move_board, Game2048
    rng = np.random.default_rng(0)
    for k in range(n):
        board = np.where(rng.random((4, 4)) < 0.25, 0,
                         2 ** rng.integers(1, 12, size=(4, 4))).astype(np.int64)
        b = to_bitboard(board)
        assert np.array_equal(to_array(b), board)
        for a in range(4):
            ref, ref_score, _ = move_board(board, a)
            mine, my_score = move(b, a)
            assert np.array_equal(to_array(mine), ref), (k, a, board, to_array(mine), ref)
            assert my_score == ref_score, (k, a, board)
    # legality must match the env's action mask along real trajectories
    env, prng = Game2048(seed=1), random.Random(1)
    checked = 0
    for g in range(30):
        s, info = env.reset(seed=100 + g)
        while True:
            b = to_bitboard(s)
            legal = [move(b, a)[0] != b for a in range(4)]
            assert legal == list(info["action_mask"]), (s, legal, info["action_mask"])
            checked += 1
            acts = [a for a in range(4) if legal[a]]
            s, _, term, trunc, info = env.step(prng.choice(acts))
            if term or trunc:
                break
    # speed
    V, r = NTupleValue(), random.Random(0)
    b, t0, steps = spawn(spawn(0, r), r), time.perf_counter(), 0
    while time.perf_counter() - t0 < 2.0:
        best = V.best_action(b)
        if best is None:
            b = spawn(spawn(0, r), r)
            continue
        V.update_f(best[3], 0.0)
        b = spawn(best[1], r)
        steps += 1
    print(f"selftest OK: {n} random boards x 4 moves match env.move_board; "
          f"{checked} trajectory masks match; ~{steps / 2.0:.0f} train steps/s")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--selftest", action="store_true")
    p.add_argument("--id")
    p.add_argument("--games", type=int, default=5000)
    p.add_argument("--alpha", type=float, default=0.0025)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--log-every", type=int, default=500)
    p.add_argument("--checkpoint-every", type=int, default=0)
    p.add_argument("--init", help="continue training from a weights_*.npy file")
    a = p.parse_args()
    if a.selftest:
        selftest()
    else:
        if not a.id:
            sys.exit("--id required")
        train(a)
