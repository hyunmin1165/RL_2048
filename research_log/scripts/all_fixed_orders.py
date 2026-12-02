"""Evaluate all 24 fixed action-priority orders with the shared evaluation loop (100 games, seed 2026).

Writes research_log/fixed_orders.csv. Purpose: policy-gradient models in this project collapsed to a
fixed argmax order, so the full table shows which 'learned' scores are just a lucky/unlucky order.
"""
import csv
from itertools import permutations
from pathlib import Path
import numpy as np
from eval_custom import RL2048  # noqa: F401  (sets sys.path)
from evaluate import evaluate_agent
from baseline_fixed_priority import FixedPriority

NAMES = "ULRD"  # env ids 0 up, 1 left, 2 right, 3 down
rows = []
for order in permutations(range(4)):
    rec = evaluate_agent(FixedPriority(order), 100, 2026, 20000, progress=False)
    sc = np.array([r["score"] for r in rec], float)
    mt = np.array([r["max_tile"] for r in rec])
    rows.append({"order": ">".join(NAMES[a] for a in order), "ids": "".join(map(str, order)),
                 "mean_score": round(sc.mean(), 1), "score_std": round(sc.std(ddof=1), 1),
                 "rate_512": float(np.mean(mt >= 512)), "rate_1024": float(np.mean(mt >= 1024)),
                 "best_tile": int(mt.max())})
rows.sort(key=lambda r: -r["mean_score"])
out = Path(__file__).resolve().parents[1] / "fixed_orders.csv"
with out.open("w", newline="", encoding="utf-8-sig") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
for r in rows:
    print(r)
