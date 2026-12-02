"""Run a list of evaluation commands, N at a time; skip a job whose output JSON already exists.

Each line of the jobs file: <output.json> <TAB> <command run in research_log/scripts>.
Resumable: rerunning the same jobs file only runs the jobs that have no output yet.

  python queue_evals.py --jobs ../../rl2048/outputs/exp/plan_queue/evals_R402.txt --parallel 6
"""
import argparse
import shlex
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent


def run(job, log):
    out, cmd = job
    if Path(out).exists():
        return f"skip {out}"
    t0 = time.time()
    with open(log, "a", encoding="utf-8") as f:
        f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} start {out}\n")
    # no shell: on Windows shell=True means cmd.exe, which cannot run "../../.../python.exe" (bug found
    # 11-27: every taste-run eval failed in 0 s). A relative executable is resolved against this folder.
    args = shlex.split(cmd)
    if args[0].startswith("."):
        args[0] = str((HERE / args[0]).resolve())
    r = subprocess.run(args, cwd=HERE, capture_output=True, text=True)
    with open(log, "a", encoding="utf-8") as f:
        f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} end   {out} rc={r.returncode} {time.time() - t0:.0f}s\n")
        if r.returncode:
            f.write(r.stdout[-2000:] + r.stderr[-4000:] + "\n")
    return f"rc={r.returncode} {out}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--jobs", required=True)
    p.add_argument("--parallel", type=int, default=6)
    a = p.parse_args()
    jobs = []
    for line in Path(a.jobs).read_text(encoding="utf-8").splitlines():
        if line.strip() and not line.startswith("#"):
            out, cmd = line.split("\t", 1)
            jobs.append((out, cmd))
    log = Path(a.jobs).with_suffix(".log")
    with ThreadPoolExecutor(a.parallel) as ex:
        for msg in ex.map(lambda j: run(j, log), jobs):
            print(msg, flush=True)


if __name__ == "__main__":
    main()
