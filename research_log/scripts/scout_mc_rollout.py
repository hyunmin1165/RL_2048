"""Scout M5xx: pure Monte Carlo rollout planning — NO learning at all.

For each legal action: apply it, then run K random playouts of at most L moves (random spawn, uniformly
random legal moves) and average the score collected. Pick the action with the best
  immediate score + mean playout score.
Uses the bitboard rules from ntuple_td.py (verified against rl2048.env), evaluation uses the official env.

Usage: python scout_mc_rollout.py ID ROLLOUTS DEPTH [EPISODES] [WORKERS]
"""
import random
import sys
from ntuple_td import move, spawn, to_bitboard, OUT_ROOT
from agents.base_agent import ActionResult


class MCRollout:
    def __init__(self, rollouts=30, depth=40, seed=0):
        self.K, self.L = rollouts, depth
        self.rng = random.Random(seed)

    def _playout(self, b):
        rng, total, acts = self.rng, 0, [0, 1, 2, 3]
        for _ in range(self.L):
            rng.shuffle(acts)
            for a in acts:
                nb, r = move(b, a)
                if nb != b:
                    break
            else:
                return total  # game over inside the playout
            total += r
            b = spawn(nb, rng)
        return total

    def best_action_b(self, b, legal=None):
        best = None
        for a in range(4):
            after, r = move(b, a)
            if (legal is not None and not legal[a]) or after == b:
                continue
            v = r + sum(self._playout(spawn(after, self.rng)) for _ in range(self.K)) / self.K
            if best is None or v > best[1]:
                best = (a, v)
        return None if best is None else best[0]

    def act(self, state, action_mask, training=False):
        return ActionResult(self.best_action_b(to_bitboard(state), action_mask))


def make(rollouts, depth, seed=0):
    return MCRollout(rollouts, depth, seed)


if __name__ == "__main__":
    from eval_custom import run_eval_parallel
    run_id, K, L = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    episodes = int(sys.argv[4]) if len(sys.argv) > 4 else 100
    workers = int(sys.argv[5]) if len(sys.argv) > 5 else 8
    run_eval_parallel("scout_mc_rollout:make", {"rollouts": K, "depth": L}, f"mc_K{K}_L{L}",
                      OUT_ROOT / f"{run_id}_eval", episodes=episodes, workers=workers,
                      training_config={"algorithm": "mc_rollout_planning", "network": "", "encoding": "",
                                       "reward": "score", "rollouts": K, "depth": L},
                      note=f"no learning: {K} random playouts of <= {L} moves per legal action")
