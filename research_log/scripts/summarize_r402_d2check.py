"""Depth-2 internal check summary -> rl2048/outputs/exp/plan_eval/R402d2_summary.md

R402g15M (aux patterns) vs R401g2M, learned spawn model, depth 2, fresh seeds 80,000,000 + k*1,000,000
(500 games each, same seeds for both models). Rule set before running: difference > 2 SE => aux + depth 2 is
stronger. Also shows the paired per-seed differences and the earlier R401g2M depth-2 result (313,031, seeds 30M-35M).
"""
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / "rl2048" / "outputs" / "exp"
E = ROOT / "plan_eval" / "R402d2"


def agg(ds):
    if not ds:
        return None
    n = sum(d["games"] for d in ds)
    m = sum(d["mean"] * d["games"] for d in ds) / n
    var = sum((d["std"] ** 2) * (d["games"] - 1) + d["games"] * (d["mean"] - m) ** 2 for d in ds) / (n - 1)
    out = {"n": n, "mean": m, "se": math.sqrt(var / n)}
    for t in ("r8192", "r16384", "r32768"):
        out[t] = sum(d[t] * d["games"] for d in ds) / n
    out["c32768"] = sum(round(d["r32768"] * d["games"]) for d in ds)
    out["sec"] = sum(d["seconds"] for d in ds) / n
    return out


def load(prefix):
    res = {}
    for k in range(6):
        f = E / f"{prefix}_s{k}.json"
        if f.exists():
            res[k] = json.loads(f.read_text())
    return res


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    a_runs, b_runs = load("r402g15M_d2"), load("r401g2M_d2")
    a, b = agg(list(a_runs.values())), agg(list(b_runs.values()))
    L = ["# R402g15M vs R401g2M: 깊이 2 내부 평가 (배운 확률, 새 시드 80,000,000~85,000,000, 500판 × 6)", "",
         "| 모델 | 판 수 | 평균 | 표준오차 | 8192 | 16384 | 32768 | 판당 초 (1프로세스) |", "|---|---|---|---|---|---|---|---|"]
    for label, x in (("R402g15M (보조 패턴) + 깊이 2", a), ("R401g2M + 깊이 2", b)):
        if x:
            L.append(f"| {label} | {x['n']:,} | {x['mean']:,.0f} | {x['se']:,.0f} | {100 * x['r8192']:.1f}% | "
                     f"{100 * x['r16384']:.1f}% | {100 * x['r32768']:.2f}% ({x['c32768']}판) | {x['sec']:.1f} |")
    if a and b:
        d, s = a["mean"] - b["mean"], math.sqrt(a["se"] ** 2 + b["se"] ** 2)
        L += ["", f"차이: {d:+,.0f} ± {s:,.0f} (표준오차 {d / s:.1f}개). 기준(실행 전에 정함): 표준오차 2개를 넘으면 "
                  f"보조 패턴 + 깊이 2가 더 강함 → {'넘음' if d > 2 * s else ('반대 방향으로 넘음' if d < -2 * s else '넘지 못함')}."]
        common = sorted(set(a_runs) & set(b_runs))
        if common:
            L += ["", "시드별 (500판씩, 같은 시드):", "", "| 시드 | R402g15M | R401g2M | 차이 |", "|---|---|---|---|"]
            for k in common:
                x, y = a_runs[k]["mean"], b_runs[k]["mean"]
                L.append(f"| {80_000_000 + 1_000_000 * k:,} | {x:,.0f} | {y:,.0f} | {x - y:+,.0f} |")
    L += ["", "참고: 예전 R401g2M 깊이 2 내부 평가 313,031 ± 1,163 (6,000판, 시드 30,000,000~35,000,000)."]
    out = ROOT / "plan_eval" / "R402d2_summary.md"
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
