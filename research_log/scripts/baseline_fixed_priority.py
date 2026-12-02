"""Baseline B2: fixed action priority (no learning, no look-ahead).

Picks the first legal action in a fixed order. 'up>left>right>down' is exactly what the default
REINFORCE model's argmax collapsed to (see 01_baseline.md), so this is the honest reference for it.
Usage: python baseline_fixed_priority.py <output_dir> [order e.g. 0123]
"""
import sys
from eval_custom import run_eval
from agents.base_agent import ActionResult

NAMES = ("up", "left", "right", "down")


class FixedPriority:
    def __init__(self, order):
        self.order = order

    def act(self, state, action_mask, training=False):
        for a in self.order:
            if action_mask[a]:
                return ActionResult(a)
        raise ValueError("no legal action")


if __name__ == "__main__":
    out = sys.argv[1]
    order = [int(c) for c in (sys.argv[2] if len(sys.argv) > 2 else "0123")]
    label = ">".join(NAMES[a] for a in order)
    run_eval(FixedPriority(order), f"fixed_{''.join(map(str, order))}", out,
             training_config={"algorithm": "fixed_priority", "network": "", "encoding": "",
                              "reward": "", "order": label},
             note=f"fixed priority {label}; first legal action")
