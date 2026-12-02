"""Small shared helpers for scouting scripts: a bitboard game object and a one-hot encoder.

Rules come from ntuple_td.py (verified against rl2048.env.move_board by `ntuple_td.py --selftest`).
Encoding: 16 cells x 16 exponent levels (0 = empty .. 15 = 32768) -> 256-dim one-hot vector.
"""
import torch
import torch.nn.functional as F
from ntuple_td import move, spawn


def exps(b):
    return [(b >> (4 * i)) & 0xF for i in range(16)]


def encode(e):
    """LongTensor (N, 16) of exponents -> float (N, 256) one-hot."""
    return F.one_hot(e, 16).float().view(e.shape[0], 256)


def max_tile(b):
    return 1 << max((b >> (4 * i)) & 0xF for i in range(16))


class Game:
    """One 2048 game on a bitboard. moves[a] = (afterstate, score_gain); mask[a] = legal."""
    def __init__(self, rng):
        self.rng = rng
        self.reset()

    def reset(self):
        self.b = spawn(spawn(0, self.rng), self.rng)
        self.score = 0
        self._refresh()

    def _refresh(self):
        self.moves = [move(self.b, a) for a in range(4)]
        self.mask = [m[0] != self.b for m in self.moves]

    def step(self, a):
        after, r = self.moves[a]
        self.score += r
        self.b = spawn(after, self.rng)
        self._refresh()
        return r, not any(self.mask)
