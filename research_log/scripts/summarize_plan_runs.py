"""Collect plan_eval results (R401 control after 2M, R402 = auxiliary patterns, R403 = late-board restarts)
into one Markdown table, with environment steps and seconds at each checkpoint (read from train_log.csv).

  python summarize_plan_runs.py   -> rl2048/outputs/exp/plan_eval/summary.md
"""
import csv
import json
import re
from pathlib import Path

OUT = Path(__file__).resolve().parents[2] / "rl2048" / "outputs" / "exp"


def steps_at(run, games):
    f = OUT / run / "train_log.csv"
    if not f.exists():
        return None, None
    rows = list(csv.DictReader(open(f, encoding="utf-8")))
    if not rows:
        return None, None
    if games is None:
        r = rows[-1]
    else:
        r = min(rows, key=lambda x: abs(int(x["games"]) - games))
    return int(r["env_steps"]), float(r["seconds"])


def main():
    lines = ["| run | checkpoint | games | env steps (10^9) | seconds | greedy 10k mean | greedy 16384 | "
             "depth-1 5k mean | depth-1 16384 | depth-1 32768 |", "|" + "---|" * 10]
    for run in ("R401", "R402", "R403"):
        d = OUT / "plan_eval" / run
        if not d.exists():
            continue
        names = sorted({f.name.split("_")[0] for f in d.glob("*.json")},
                       key=lambda n: (n == "final", int(re.sub(r"\D", "", n) or 0)))
        for n in names:
            games = None if n == "final" else int(n[1:])
            st, sec = steps_at(run, games)
            g = d / f"{n}_greedy10k.json"
            k = d / f"{n}_d1_5k.json"
            gj = json.loads(g.read_text()) if g.exists() else {}
            kj = json.loads(k.read_text()) if k.exists() else {}

            def f(x, nd=0, pct=False):
                if x is None:
                    return "-"
                return f"{100 * x:.{nd}f}%" if pct else f"{x:,.{nd}f}"
            lines.append(f"| {run} | {n} | {games if games else '-'} | {f(st / 1e9 if st else None, 1)} | "
                         f"{f(sec)} | {f(gj.get('mean'))} | {f(gj.get('r16384'), 1, True)} | {f(kj.get('mean'))} | "
                         f"{f(kj.get('r16384'), 1, True)} | {f(kj.get('r32768'), 2, True)} |")
    lines.append("")
    lines.append("Standard errors: greedy 10k mean about 950, depth-1 5k mean about 1,300. R401 rows after g2000000 "
                 "are the control (same settings, no change); its env steps count from the start of R401.")
    out = OUT / "plan_eval" / "summary.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
