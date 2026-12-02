"""Scout G8xx: PPO (clipped surrogate, GAE, shared actor-critic MLP, action masking, 32 parallel games).

Question: was the policy-gradient failure (03_policy_gradient.md) a REINFORCE problem, or does a properly
built modern policy-gradient method also fail at this budget?
Training: bitboard games (fast rules), wall-clock budget. Reward = score gain / 100.
Evaluation: argmax of masked logits on the OFFICIAL env (100 games, seed 2026).
Guards against the fixed-order trap: logs training (sampled-policy) scores and entropy.

Usage: python scout_ppo.py ID [--minutes 15 --envs 32 --steps 128]
"""
import argparse
import json
import random
import time

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

from fastvec import Game, exps, encode, max_tile
from ntuple_td import to_bitboard, OUT_ROOT
from agents.base_agent import ActionResult
from eval_custom import run_eval


class Net(nn.Module):
    def __init__(self, h=256):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(256, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU())
        self.pi = nn.Linear(h, 4)
        self.v = nn.Linear(h, 1)

    def forward(self, x):
        z = self.body(x)
        return self.pi(z), self.v(z).squeeze(-1)


class PPOAgent:
    def __init__(self, net):
        self.net = net.eval()

    @torch.no_grad()
    def act(self, state, action_mask, training=False):
        e = torch.tensor([exps(to_bitboard(state))])
        logits, _ = self.net(encode(e))
        logits = logits[0].masked_fill(~torch.as_tensor(np.asarray(action_mask, bool)), -torch.inf)
        return ActionResult(int(logits.argmax().item()))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("id")
    p.add_argument("--minutes", type=float, default=15)
    p.add_argument("--envs", type=int, default=32)
    p.add_argument("--steps", type=int, default=128)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--minibatch", type=int, default=512)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--lam", type=float, default=0.95)
    p.add_argument("--clip", type=float, default=0.2)
    p.add_argument("--ent", type=float, default=0.01)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    torch.manual_seed(a.seed)
    torch.set_num_threads(a.threads)
    out = OUT_ROOT / a.id
    out.mkdir(parents=True, exist_ok=False)
    games = [Game(random.Random(500000 + a.seed * 1000 + i)) for i in range(a.envs)]
    net = Net()
    opt = torch.optim.Adam(net.parameters(), lr=a.lr, eps=1e-5)
    T, N = a.steps, a.envs
    log = (out / "ppo_log.csv").open("w", encoding="utf-8")
    log.write("update,env_steps,seconds,games_done,mean_score_window,rate_2048_window,entropy,approx_kl,value_loss\n")
    t0, steps, update, finished = time.perf_counter(), 0, 0, []
    while time.perf_counter() - t0 < a.minutes * 60:
        E = torch.zeros(T, N, 16, dtype=torch.long)
        MK = torch.zeros(T, N, 4, dtype=torch.bool)
        A = torch.zeros(T, N, dtype=torch.long)
        LP, V, R, D = (torch.zeros(T, N) for _ in range(4))
        for t in range(T):
            e = torch.tensor([exps(g.b) for g in games])
            mk = torch.tensor([g.mask for g in games])
            with torch.no_grad():
                logits, v = net(encode(e))
                dist = Categorical(logits=logits.masked_fill(~mk, -1e9))
                act = dist.sample()
            E[t], MK[t], A[t], LP[t], V[t] = e, mk, act, dist.log_prob(act), v
            for i, g in enumerate(games):
                r, done = g.step(int(act[i]))
                R[t, i] = r / 100.0
                D[t, i] = float(done)
                if done:
                    finished.append((g.score, max_tile(g.b)))
                    g.reset()
            steps += N
        with torch.no_grad():
            _, last_v = net(encode(torch.tensor([exps(g.b) for g in games])))
        adv = torch.zeros(T, N)
        gae = torch.zeros(N)
        for t in reversed(range(T)):
            nxt = last_v if t == T - 1 else V[t + 1]
            nonterm = 1.0 - D[t]
            delta = R[t] + a.gamma * nxt * nonterm - V[t]
            gae = delta + a.gamma * a.lam * nonterm * gae
            adv[t] = gae
        ret = adv + V
        fE, fMK, fA, fLP, fADV, fRET = (x.reshape(T * N, *x.shape[2:]) for x in (E, MK, A, LP, adv, ret))
        fADV = (fADV - fADV.mean()) / (fADV.std() + 1e-8)
        ents, kls, vls = [], [], []
        for _ in range(a.epochs):
            perm = torch.randperm(T * N)
            for s in range(0, T * N, a.minibatch):
                idx = perm[s:s + a.minibatch]
                logits, v = net(encode(fE[idx]))
                dist = Categorical(logits=logits.masked_fill(~fMK[idx], -1e9))
                lp = dist.log_prob(fA[idx])
                ratio = torch.exp(lp - fLP[idx])
                pg = -torch.min(ratio * fADV[idx],
                                torch.clamp(ratio, 1 - a.clip, 1 + a.clip) * fADV[idx]).mean()
                vl = 0.5 * ((v - fRET[idx]) ** 2).mean()
                ent = dist.entropy().mean()
                loss = pg + 0.5 * vl - a.ent * ent
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                opt.step()
                ents.append(ent.item())
                kls.append((fLP[idx] - lp).mean().item())
                vls.append(vl.item())
        update += 1
        if update % 10 == 0:
            win = finished[-200:]
            ms = np.mean([s for s, _ in win]) if win else float("nan")
            r2048 = np.mean([m >= 2048 for _, m in win]) if win else float("nan")
            line = (f"{update},{steps},{time.perf_counter() - t0:.0f},{len(finished)},{ms:.0f},{r2048:.3f},"
                    f"{np.mean(ents):.3f},{np.mean(kls):.4f},{np.mean(vls):.3f}")
            log.write(line + "\n")
            log.flush()
            print(f"[{a.id}] upd {update} steps {steps} t={time.perf_counter() - t0:.0f}s games={len(finished)} "
                  f"score(last200)={ms:.0f} 2048={r2048:.0%} ent={np.mean(ents):.3f} kl={np.mean(kls):.4f}",
                  flush=True)
    log.close()
    elapsed = time.perf_counter() - t0
    torch.save(net.state_dict(), out / "model.pt")
    cfg = {"algorithm": "ppo", "network": "mlp_onehot256_h256_shared", "encoding": "onehot_16x16",
           "reward": "score/100", **{k: v for k, v in vars(a).items() if k != "id"}}
    (out / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    (out / "run_info.json").write_text(json.dumps({
        "algorithm": "ppo", "network": cfg["network"], "environment_steps": steps,
        "completed_episodes": len(finished), "truncated_episodes": 0, "seconds": elapsed,
        "steps_per_second": steps / elapsed}, indent=2), encoding="utf-8")
    run_eval(PPOAgent(net), f"ppo_{a.id}", OUT_ROOT / f"{a.id}_eval", training_config=cfg,
             note="argmax of masked PPO policy logits")


if __name__ == "__main__":
    main()
