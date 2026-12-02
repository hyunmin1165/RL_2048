"""Append (or replace) one experiment row in research_log/experiments.csv.

Reads numbers directly from the evaluation folder (summary.json, episodes.csv) and, if given,
the training folder (run_info.json, config.json), so the ledger never relies on hand-copied numbers.

Example:
  python log_result.py --id D101 --group dqn --desc "..." --changes "reward_scale=0.01" \
      --train ../../rl2048/outputs/exp/D101_x --eval ../../rl2048/outputs/exp/D101_x_eval
"""
import argparse
import csv
import json
from datetime import date
from pathlib import Path

LOG = Path(__file__).resolve().parents[1]
LEDGER = LOG / "experiments.csv"
PROJECT = LOG.parent
FIELDS = ["id", "date", "group", "description", "changes", "algorithm", "network", "encoding",
          "reward", "train_steps", "train_games", "train_seconds", "eval_episodes", "mean_score",
          "score_std", "rate_512", "rate_1024", "rate_2048", "best_tile", "train_dir", "eval_dir",
          "notes"]


def rel(path):
    if not path:
        return ""
    p = Path(path).resolve()
    try:
        return p.relative_to(PROJECT).as_posix()
    except ValueError:
        return p.as_posix()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig")) if Path(path).exists() else {}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--id", required=True)
    p.add_argument("--group", required=True)
    p.add_argument("--desc", required=True)
    p.add_argument("--changes", default="")
    p.add_argument("--eval", required=True)
    p.add_argument("--train")
    p.add_argument("--notes", default="")
    a = p.parse_args()

    ev = Path(a.eval)
    s = read_json(ev / "summary.json")
    with (ev / "episodes.csv").open(encoding="utf-8-sig") as f:
        best = max(int(r["max_tile"]) for r in csv.DictReader(f))
    cfg = read_json(ev / "evaluation_config.json").get("training_config") or {}
    run = {}
    if a.train:
        run = read_json(Path(a.train) / "run_info.json")
        cfg = cfg or read_json(Path(a.train) / "config.json")

    def fmt(x, nd):
        return "" if x is None else round(float(x), nd)

    row = {"id": a.id, "date": date.today().isoformat(), "group": a.group,
           "description": a.desc, "changes": a.changes,
           "algorithm": cfg.get("algorithm", ""), "network": cfg.get("network", ""),
           "encoding": cfg.get("encoding", ""), "reward": cfg.get("reward", ""),
           "train_steps": run.get("environment_steps", cfg.get("total_steps", "")) if a.train else "",
           "train_games": run.get("completed_episodes", ""),
           "train_seconds": fmt(run.get("seconds"), 1) if run else "",
           "eval_episodes": s["episodes_requested"], "mean_score": fmt(s["mean_score"], 1),
           "score_std": fmt(s["score_std"], 1), "rate_512": s["rate_512"],
           "rate_1024": s["rate_1024"], "rate_2048": s["rate_2048"], "best_tile": best,
           "train_dir": rel(a.train), "eval_dir": rel(a.eval), "notes": a.notes}
    if not s.get("evaluation_complete", True):
        warn = (f"INCOMPLETE (evaluation_complete=false): {s['episodes_requested'] - s['episodes_completed']} "
                f"episode(s) truncated at the step cap; mean is over {s['episodes_completed']} completed games")
        print("WARNING:", warn)
        row["notes"] = (row["notes"] + "; " if row["notes"] else "") + warn

    rows = []
    if LEDGER.exists():
        with LEDGER.open(encoding="utf-8-sig", newline="") as f:
            rows = [r for r in csv.DictReader(f) if r["id"] != a.id]
    rows.append(row)
    with LEDGER.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    print(f"logged {a.id}: mean={row['mean_score']} 512={row['rate_512']} best={best}")


if __name__ == "__main__":
    main()
