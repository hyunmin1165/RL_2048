"""Evaluate a trained n-tuple value function with expectimax look-ahead at decision time.

depth = number of chance (tile-spawn) layers searched before falling back to the learned V.
  depth 0 : greedy argmax r + V(afterstate)          (exactly the training-time policy)
  depth 1 : move -> all spawns (2:0.9, 4:0.1, uniform empty cell) -> best move -> V
Learning is unchanged; only action selection uses the known game rules for look-ahead.

Usage: python ntuple_search_eval.py RUN_ID WEIGHTS_FILE DEPTH [EPISODES]
"""
import sys
from ntuple_td import NTupleValue, move, features, to_bitboard, OUT_ROOT
from eval_custom import run_eval
from agents.base_agent import ActionResult


class SearchAgent:
    def __init__(self, V, depth):
        self.V, self.depth = V, depth
        self.cache = {}

    def value(self, after):
        return self.V.value_f(features(after))

    def chance(self, after, depth):
        if depth == 0:
            return self.value(after)
        key = (after, depth)
        if key in self.cache:
            return self.cache[key]
        empties = [i for i in range(16) if not (after >> (4 * i)) & 0xF]
        total = 0.0
        for i in empties:
            for tile, p in ((1, 0.9), (2, 0.1)):
                b = after | (tile << (4 * i))
                best = None
                for a in range(4):
                    nxt, r = move(b, a)
                    if nxt == b:
                        continue
                    q = r + self.chance(nxt, depth - 1)
                    if best is None or q > best:
                        best = q
                total += p * (best if best is not None else 0.0)
        v = total / len(empties)
        self.cache[key] = v
        return v

    def act(self, state, action_mask, training=False):
        b = to_bitboard(state)
        self.cache.clear()
        best = None
        for a in range(4):
            if not action_mask[a]:
                continue
            after, r = move(b, a)
            q = r + self.chance(after, self.depth)
            if best is None or q > best[1]:
                best = (a, q)
        return ActionResult(best[0])


if __name__ == "__main__":
    run_id, weights, depth = sys.argv[1], sys.argv[2], int(sys.argv[3])
    episodes = int(sys.argv[4]) if len(sys.argv) > 4 else 100
    V = NTupleValue().load(weights)
    run_eval(SearchAgent(V, depth), f"ntuple_search_d{depth}_{run_id}", OUT_ROOT / f"{run_id}_eval",
             episodes=episodes,
             training_config={"algorithm": "ntuple_td_afterstate+expectimax", "network": "ntuple_17x4",
                              "encoding": "bitboard_exponents", "reward": "score",
                              "weights": str(weights), "search_depth": depth},
             note=f"expectimax with {depth} chance layer(s) over learned afterstate V")
