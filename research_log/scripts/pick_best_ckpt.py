"""R402 full run, step 3: pick the checkpoint with the best depth-1 selection eval and write the
confirmation jobs (fresh seeds 50,000,000 + k*1,000,000, 20 x 1,000 games) for it AND for the start model
R401g2M on the same seeds.

  python pick_best_ckpt.py   -> rl2048/outputs/exp/plan_queue/evals_R402_confirm.txt, plan_eval/R402/selection.json
"""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / "rl2048" / "outputs" / "exp"
E = ROOT / "plan_eval" / "R402"
O = "../../rl2048/outputs/exp"
PY = "../../rl2048/.venv/Scripts/python.exe"
SP = f"{O}/spawn_model/model_1000.json"


def agg(files):
    ds = [json.loads(f.read_text()) for f in files]
    n = sum(d["games"] for d in ds)
    return n, sum(d["mean"] * d["games"] for d in ds) / n


def main():
    groups = {}
    for f in E.glob("sel_*_s*.json"):
        name = re.match(r"sel_(.+)_s\d+\.json", f.name).group(1)
        groups.setdefault(name, []).append(f)
    table = {name: agg(fs) for name, fs in groups.items() if len(fs) == 5}
    best = max(table, key=lambda k: table[k][1])
    (E / "selection.json").write_text(json.dumps({"best": best, "table": table}, indent=2), encoding="utf-8")
    wfile = f"weights_{best}.npz"
    lines = []
    for k in range(20):
        seed = 50_000_000 + 1_000_000 * k
        # as_posix: queue_evals.py splits commands with shlex (POSIX mode), which would eat Windows backslashes
        # (11-28: the first confirmation outputs landed in scripts/ as "codex_workspaceunivRL...json")
        a = (E / f"confirm_R402_{best}_s{k}.json").as_posix()
        b = (E / f"confirm_R401g2M_s{k}.json").as_posix()
        lines.append(f"{a}\t{PY} nt6aux.py evalint --weights {O}/R402/{wfile} --games 1000 --depth 1 --thr 0 "
                     f"--seed {seed} --spawn-model {SP} --save {a}")
        lines.append(f"{b}\t{PY} nt6.py evalint --weights {O}/R401/weights_g2000000.npy --games 1000 --depth 1 "
                     f"--thr 0 --seed {seed} --spawn-model {SP} --save {b}")
    out = ROOT / "plan_queue" / "evals_R402_confirm.txt"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"best checkpoint: {best} (selection mean {table[best][1]:.0f} over {table[best][0]} games); "
          f"{len(lines)} confirmation jobs")


if __name__ == "__main__":
    main()
