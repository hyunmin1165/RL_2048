"""Summarize the 30-minute taste runs R402t (auxiliary patterns) and R403t (16384 restarts) against the
start model R401g2M and the control trajectory R401 (same settings, no change) at matched env steps.

  python summarize_taste.py   -> rl2048/outputs/exp/plan_eval/taste_summary.md
"""
import csv
import json
import math
from pathlib import Path

OUT = Path(__file__).resolve().parents[2] / "rl2048" / "outputs" / "exp"
E = OUT / "plan_eval" / "taste"


def agg(files):
    ds = [json.loads(f.read_text()) for f in files if f.exists()]
    if not ds:
        return None
    n = sum(d["games"] for d in ds)
    m = sum(d["mean"] * d["games"] for d in ds) / n
    var = sum((d["std"] ** 2) * (d["games"] - 1) + d["games"] * (d["mean"] - m) ** 2 for d in ds) / (n - 1)
    r = {k: sum(d[k] * d["games"] for d in ds) / n for k in ("r16384", "r32768")}
    return {"n": n, "mean": m, "se": math.sqrt(var / n), **r}


def log_rows(run):
    f = OUT / run / "train_log.csv"
    return list(csv.DictReader(open(f, encoding="utf-8"))) if f.exists() else []


def control_mean_at(extra_steps):
    """R401 training-time mean (20k-game window) after the 2M-game point, at the same number of env steps."""
    rows = log_rows("R401")
    base = next(int(r["env_steps"]) for r in rows if int(r["games"]) == 2000000)
    target = base + extra_steps
    r = min(rows, key=lambda x: abs(int(x["env_steps"]) - target))
    return float(r["mean_score"]), int(r["games"])


def main():
    import sys
    sys.stdout.reconfigure(encoding="utf-8")  # the Windows console default (cp949) cannot print some symbols
    ref_g = json.loads((OUT / "evalint10k" / "R401g2M.json").read_text())
    lines = ["# 맛보기 결과 (R402t, R403t, 각 30분)", "",
             "| 모델 | 학습 추가량 | 탐욕 1만 판 (시드 10,000,000) | 깊이 1 5,000판 (배운 확률, 시드 30,000,000~) | "
             "깊이 1 16384 / 32768 |", "|---|---|---|---|---|",
             f"| R401g2M (출발점) | – | {ref_g['mean']:,.0f} ± {ref_g['std'] / 100:,.0f} | "
             f"290,134 ± 648 (2만 판, 10번 문서) | 69.7% / 0.52% |"]
    for run in ("R402t", "R403t"):
        info_f = OUT / run / "run_info.json"
        info = json.loads(info_f.read_text()) if info_f.exists() else {}
        g = agg([E / f"{run}_greedy10k.json"])
        d = agg([E / f"{run}_d1_s{k}.json" for k in range(5)])
        add = (f"{info.get('completed_episodes', 0):,}판, {info.get('environment_steps', 0) / 1e9:.1f}×10^9 스텝, "
               f"{info.get('seconds', 0) / 60:.0f}분") if info else "-"
        gs = f"{g['mean']:,.0f} ± {g['se']:,.0f}" if g else "-"
        ds = f"{d['mean']:,.0f} ± {d['se']:,.0f} ({d['n']}판)" if d else "-"
        dr = f"{100 * d['r16384']:.1f}% / {100 * d['r32768']:.2f}%" if d else "-"
        lines.append(f"| {run} | {add} | {gs} | {ds} | {dr} |")
    lines += ["", "## 학습 중 평균 (처음부터 시작한 판, 마지막 2만 판 구간) vs 대조군 R401 (같은 추가 스텝)", "",
              "| 모델 | 추가 스텝 | 학습 중 평균 | 대조군 R401 같은 시점 |", "|---|---|---|---|"]
    for run in ("R402t", "R403t"):
        rows = log_rows(run)
        if not rows:
            continue
        last = rows[-1]
        st = int(last["env_steps"])
        cm, cg = control_mean_at(st)
        lines.append(f"| {run} | {st / 1e9:.1f}×10^9 | {float(last['mean_score']):,.0f} | {cm:,.0f} (R401 {cg:,}판 시점) |")
    lines += ["", "표준오차: 탐욕 1만 판 약 950, 깊이 1 5,000판 약 1,300, 학습 중 2만 판 구간 약 650.",
              "30분은 짧아서 효과가 수천 점 이상일 때만 구분돼요."]
    out = OUT / "plan_eval" / "taste_summary.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
