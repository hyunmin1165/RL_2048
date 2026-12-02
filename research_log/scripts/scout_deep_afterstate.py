"""Scout V8xx: afterstate TD(0) with a NEURAL NETWORK value function (instead of an n-tuple network).

Question: is the n-tuple success (04_ntuple_td.md) due to the afterstate STRUCTURE, or due to the n-tuple
REPRESENTATION? Same learning rule as the n-tuple prototype:
  act greedily: argmax_a  r_a + V(afterstate_a)          (no epsilon)
  target for previous afterstate: r_next + V_target(next chosen afterstate), 0 at game over
Neural specifics: MLP on 256-dim one-hot afterstate, replay buffer, target network, values in units of 1000 points.
32 parallel bitboard games, wall-clock budget. Evaluation on the OFFICIAL env (100 games, seed 2026).

Usage: python scout_deep_afterstate.py ID [--minutes 15]
"""
import argparse
import copy
import json
import random
import time

import numpy as np
import torch
from torch import nn

from fastvec import Game, exps, encode, max_tile
from ntuple_td import move, to_bitboard, OUT_ROOT
from agents.base_agent import ActionResult
from eval_custom import run_eval

SCALE = 1000.0


def make_net(h=256):
    return nn.Sequential(nn.Linear(256, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, 1))


class AfterstateAgent:
    def __init__(self, net):
        self.net = net.eval()

    @torch.no_grad()
    def act(self, state, action_mask, training=False):
        b = to_bitboard(state)
        cand = [(a,) + move(b, a) for a in range(4) if action_mask[a]]
        v = self.net(encode(torch.tensor([exps(after) for _, after, _ in cand]))).squeeze(-1)
        q = [r / SCALE + float(v[k]) for k, (_, _, r) in enumerate(cand)]
        return ActionResult(cand[int(np.argmax(q))][0])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("id")
    p.add_argument("--minutes", type=float, default=15)
    p.add_argument("--envs", type=int, default=32)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--capacity", type=int, default=200000)
    p.add_argument("--warmup", type=int, default=5000)
    p.add_argument("--sync", type=int, default=1000)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    torch.manual_seed(a.seed)
    torch.set_num_threads(a.threads)
    np_rng = np.random.default_rng(a.seed)
    out = OUT_ROOT / a.id
    out.mkdir(parents=True, exist_ok=False)
    net = make_net()
    tgt = copy.deepcopy(net).requires_grad_(False)
    opt = torch.optim.Adam(net.parameters(), lr=a.lr)
    cap = a.capacity
    RA = np.zeros((cap, 16), np.int64)
    RN = np.zeros((cap, 16), np.int64)
    RR = np.zeros(cap, np.float32)
    RD = np.zeros(cap, np.float32)
    size = pos = 0

    def push(after_e, r, next_e, done):
        nonlocal size, pos
        RA[pos], RR[pos], RD[pos] = after_e, r, done
        RN[pos] = next_e if next_e is not None else 0
        pos = (pos + 1) % cap
        size = min(size + 1, cap)

    games = [Game(random.Random(600000 + a.seed * 1000 + i)) for i in range(a.envs)]
    prev = [None] * a.envs
    log = (out / "td_log.csv").open("w", encoding="utf-8")
    log.write("env_steps,seconds,updates,games_done,mean_score_window,rate_2048_window,loss\n")
    t0, steps, updates, finished, losses, last_log = time.perf_counter(), 0, 0, [], [], 0
    while time.perf_counter() - t0 < a.minutes * 60:
        cand, owner = [], []
        for i, g in enumerate(games):
            for act in range(4):
                if g.mask[act]:
                    cand.append(exps(g.moves[act][0]))
                    owner.append((i, act))
        with torch.no_grad():
            vals = net(encode(torch.tensor(cand))).squeeze(-1).tolist()
        best = {}
        for k, (i, act) in enumerate(owner):
            q = games[i].moves[act][1] / SCALE + vals[k]
            if i not in best or q > best[i][0]:
                best[i] = (q, act, cand[k])
        for i, g in enumerate(games):
            _, act, after_e = best[i]
            r = g.moves[act][1] / SCALE
            if prev[i] is not None:
                push(prev[i], r, after_e, 0.0)
            prev[i] = after_e
            _, done = g.step(act)
            if done:
                push(prev[i], 0.0, None, 1.0)
                prev[i] = None
                finished.append((g.score, max_tile(g.b)))
                g.reset()
        steps += a.envs
        if size >= a.warmup:
            idx = np_rng.integers(0, size, a.batch)
            with torch.no_grad():
                target = torch.from_numpy(RR[idx]) + (1 - torch.from_numpy(RD[idx])) * \
                    tgt(encode(torch.from_numpy(RN[idx]))).squeeze(-1)
            pred = net(encode(torch.from_numpy(RA[idx]))).squeeze(-1)
            loss = nn.functional.smooth_l1_loss(pred, target)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 10.0)
            opt.step()
            updates += 1
            losses.append(loss.item())
            if updates % a.sync == 0:
                tgt.load_state_dict(net.state_dict())
        if steps - last_log >= 100000:
            last_log = steps
            win = finished[-200:]
            ms = np.mean([s for s, _ in win]) if win else float("nan")
            r2048 = np.mean([m >= 2048 for _, m in win]) if win else float("nan")
            ls = np.mean(losses[-500:]) if losses else float("nan")
            log.write(f"{steps},{time.perf_counter() - t0:.0f},{updates},{len(finished)},{ms:.0f},{r2048:.3f},{ls:.4f}\n")
            log.flush()
            print(f"[{a.id}] steps {steps} t={time.perf_counter() - t0:.0f}s upd={updates} games={len(finished)} "
                  f"score(last200)={ms:.0f} 2048={r2048:.0%} loss={ls:.4f}", flush=True)
    log.close()
    elapsed = time.perf_counter() - t0
    torch.save(net.state_dict(), out / "model.pt")
    cfg = {"algorithm": "deep_afterstate_td0", "network": "mlp_onehot256_h256x2", "encoding": "onehot_16x16",
           "reward": "score/1000", **{k: v for k, v in vars(a).items() if k != "id"}}
    (out / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    (out / "run_info.json").write_text(json.dumps({
        "algorithm": cfg["algorithm"], "network": cfg["network"], "environment_steps": steps,
        "completed_episodes": len(finished), "truncated_episodes": 0, "seconds": elapsed,
        "steps_per_second": steps / elapsed, "updates": updates}, indent=2), encoding="utf-8")
    run_eval(AfterstateAgent(net), f"deepas_{a.id}", OUT_ROOT / f"{a.id}_eval", training_config=cfg,
             note="greedy afterstate argmax r + V_nn(afterstate)")


if __name__ == "__main__":
    main()
