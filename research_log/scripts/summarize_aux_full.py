"""R402 full run summary -> rl2048/outputs/exp/plan_eval/R402_summary.md

Selection: depth-1 (learned spawn model) 5 x 1,000 games, seeds 30,000,000 + k*1,000,000, for every R402
checkpoint and for the control R401 (start g2M, then g3M..g6M, final; same settings without auxiliary
patterns). Confirmation: best R402 checkpoint vs R401g2M on fresh seeds 50,000,000.. (20 x 1,000 games).
"""
import csv
import json
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / "rl2048" / "outputs" / "exp"
E = ROOT / "plan_eval" / "R402"


def agg(files):
    ds = [json.loads(f.read_text()) for f in files if f.exists()]
    if not ds:
        return None
    n = sum(d["games"] for d in ds)
    m = sum(d["mean"] * d["games"] for d in ds) / n
    var = sum((d["std"] ** 2) * (d["games"] - 1) + d["games"] * (d["mean"] - m) ** 2 for d in ds) / (n - 1)
    return {"n": n, "mean": m, "se": math.sqrt(var / n),
            "r16384": sum(d["r16384"] * d["games"] for d in ds) / n,
            "r32768": sum(d["r32768"] * d["games"] for d in ds) / n}


def steps_at(run, games):
    f = ROOT / run / "train_log.csv"
    if not f.exists():
        return None
    rows = list(csv.DictReader(open(f, encoding="utf-8")))
    r = rows[-1] if games is None else min(rows, key=lambda x: abs(int(x["games"]) - games))
    return int(r["env_steps"])


def key(name):
    return (name == "final", int(re.sub(r"\D", "", name) or 0))


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    L = ["# R402 (보조 패턴 본 실행) 결과", "",
         "## 저장본 고르기: 깊이 1 (배운 확률) 5,000판, 시드 30,000,000~34,000,000", "",
         "| 모델 | 저장본 | 추가 학습 (판) | 추가 스텝 (10^9) | 평균 | 표준오차 | 16384 | 32768 |", "|" + "---|" * 8]
    base2m = steps_at("R401", 2_000_000) or 0
    for run, prefix in (("R402", "sel_"), ("R401 (대조군)", "ctrl_")):
        names = sorted({re.match(rf"{prefix}(.+)_s\d+\.json", f.name).group(1) for f in E.glob(f"{prefix}*_s*.json")},
                       key=key)
        for n in names:
            a = agg(sorted(E.glob(f"{prefix}{n}_s*.json")))
            if run.startswith("R402"):
                games = None if n == "final" else int(n[1:])
                st = steps_at("R402", games)
                add_games = games if games is not None else "최종"
            else:
                games = None if n == "final" else int(n[1:])
                st = (steps_at("R401", games) or 0) - base2m
                add_games = (games - 2_000_000) if games is not None else "최종"
            L.append(f"| {run} | {n} | {add_games} | {st / 1e9 if st is not None else float('nan'):.1f} | "
                     f"{a['mean']:,.0f} | {a['se']:,.0f} | {100 * a['r16384']:.1f}% | {100 * a['r32768']:.2f}% |")
    sel = E / "selection.json"
    if sel.exists():
        best = json.loads(sel.read_text())["best"]
        a = agg(sorted(E.glob(f"confirm_R402_{best}_s*.json")))
        b = agg(sorted(E.glob("confirm_R401g2M_s*.json")))
        L += ["", f"## 확정: 새 시드 50,000,000~ (각 최대 2만 판), 선택된 저장본 {best} vs 출발점 R401g2M", "",
              "| 모델 | 판 수 | 평균 | 표준오차 | 16384 | 32768 |", "|---|---|---|---|---|---|"]
        for label, x in ((f"R402 {best}", a), ("R401g2M", b)):
            if x:
                L.append(f"| {label} | {x['n']:,} | {x['mean']:,.0f} | {x['se']:,.0f} | {100 * x['r16384']:.1f}% | "
                         f"{100 * x['r32768']:.2f}% |")
        if a and b:
            d, s = a["mean"] - b["mean"], math.sqrt(a["se"] ** 2 + b["se"] ** 2)
            L.append("")
            L.append(f"차이: {d:+,.0f} ± {s:,.0f} (표준오차 {d / s:.1f}개). 기준: 표준오차 2개를 넘으면 개선.")
    out = ROOT / "plan_eval" / "R402_summary.md"
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
