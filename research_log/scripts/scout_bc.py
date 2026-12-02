"""Scout I7xx: imitation learning — behaviour cloning of the n-tuple teacher into the STARTER CNN.

Diagnostic question: can the starter network (models.BoardCNN, one-hot, default size) represent a strong
policy when it is given good data? If yes, DQN's failure is about learning (targets/exploration/data),
not about network capacity.

1. Teacher = trained n-tuple value (greedy afterstate, default N304 weights). Play games (seeds 300000+,
   disjoint from evaluation), record (board exponents, legal mask, teacher action).
2. Train BoardCNN with masked cross-entropy (supervised, no rewards).
3. Evaluate argmax policy with the official env (100 games, seed 2026), using rl2048's encode_state.

Usage: python scout_bc.py ID [--teacher PATH --games 300 --epochs 5 --depth 32 --hidden 128]
"""
import argparse
import json
import random
import time

import numpy as np
import torch
import torch.nn.functional as F

from ntuple_td import NTupleValue, move, spawn, to_bitboard, to_array, OUT_ROOT
from eval_custom import run_eval
from agents.base_agent import ActionResult
from encoders import encode_state
from models import BoardCNN


def exps(b):
    return [(b >> (4 * i)) & 0xF for i in range(16)]


def generate(V, games, seed):
    rng = random.Random(seed)
    X, Mk, Y, G, scores = [], [], [], [], []
    for g in range(games):
        b, score = spawn(spawn(0, rng), rng), 0
        while True:
            legal = [move(b, a)[0] != b for a in range(4)]
            if not any(legal):
                break
            a, after, r, _, _ = V.best_action(b)
            X.append(exps(b))
            Mk.append(legal)
            Y.append(a)
            G.append(g)
            score += r
            b = spawn(after, rng)
        scores.append(score)
    return (np.array(X, np.int64), np.array(Mk, bool), np.array(Y, np.int64), np.array(G), scores)


def one_hot(x):
    # identical layout to rl2048.encoders.encode_state(board, 'one_hot', 32): (B, 32, 4, 4)
    return F.one_hot(x, 32).float().view(-1, 4, 4, 32).permute(0, 3, 1, 2)


class BCAgent:
    def __init__(self, model):
        self.model = model.eval()

    @torch.no_grad()
    def act(self, state, action_mask, training=False):
        x = torch.as_tensor(encode_state(state, "one_hot", 32))[None]
        logits = self.model(x)[0].masked_fill(~torch.as_tensor(np.asarray(action_mask, bool)), -torch.inf)
        return ActionResult(int(logits.argmax().item()))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("id")
    p.add_argument("--teacher", default=str(OUT_ROOT / "N304" / "weights_final.npy"))
    p.add_argument("--games", type=int, default=300)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch", type=int, default=512)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--depth", type=int, default=32)
    p.add_argument("--hidden", type=int, default=128)
    p.add_argument("--threads", type=int, default=2)
    a = p.parse_args()
    torch.manual_seed(0)
    torch.set_num_threads(a.threads)
    out = OUT_ROOT / a.id
    out.mkdir(parents=True, exist_ok=False)

    t0 = time.perf_counter()
    V = NTupleValue().load(a.teacher)
    X, Mk, Y, G, scores = generate(V, a.games, 300000)
    print(f"[{a.id}] data: {len(Y)} samples from {a.games} teacher games "
          f"(teacher mean score {np.mean(scores):.0f}) in {time.perf_counter() - t0:.0f}s", flush=True)
    fit_and_eval(a.id, out, X, Mk, Y, G, scores, t0, a.epochs, a.batch, a.lr, a.depth, a.hidden,
                 {"teacher": a.teacher, "teacher_games": a.games})


def fit_and_eval(run_id, out, X, Mk, Y, G, scores, t0, epochs, batch, lr, depth, hidden, extra_cfg):
    """Supervised fit of BoardCNN on (X exponents, Mk legal masks, Y teacher actions, G game ids),
    hold out the last 10% of games, then evaluate on the official env."""
    class A:  # keep the original variable names below
        pass
    a = A()
    a.id, a.epochs, a.batch, a.lr, a.depth, a.hidden = run_id, epochs, batch, lr, depth, hidden
    n_games = int(G.max()) + 1
    # layout check against the official encoder
    for i in np.random.default_rng(0).choice(len(Y), 5, replace=False):
        b = sum(int(e) << (4 * k) for k, e in enumerate(X[i]))
        ref = encode_state(to_array(b), "one_hot", 32)
        assert np.array_equal(one_hot(torch.from_numpy(X[i:i + 1]))[0].numpy(), ref), "encoding mismatch"

    val = G >= int(n_games * 0.9)  # hold out the last 10% of games
    Xt, Mt, Yt = (torch.from_numpy(v[~val]) for v in (X, Mk, Y))
    Xv, Mv, Yv = (torch.from_numpy(v[val]) for v in (X, Mk, Y))
    model = BoardCNN(32, a.depth, a.hidden)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    log = (out / "bc_log.csv").open("w", encoding="utf-8")
    log.write("epoch,seconds,train_loss,train_acc,val_acc\n")
    for ep in range(1, a.epochs + 1):
        model.train()
        perm = torch.randperm(len(Yt))
        tot_loss = tot_acc = n = 0
        for s in range(0, len(perm), a.batch):
            idx = perm[s:s + a.batch]
            logits = model(one_hot(Xt[idx])).masked_fill(~Mt[idx], -1e9)
            loss = F.cross_entropy(logits, Yt[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot_loss += loss.item() * len(idx)
            tot_acc += (logits.argmax(1) == Yt[idx]).sum().item()
            n += len(idx)
        model.eval()
        with torch.no_grad():
            correct = 0
            for s in range(0, len(Yv), 4096):
                lv = model(one_hot(Xv[s:s + 4096])).masked_fill(~Mv[s:s + 4096], -1e9)
                correct += (lv.argmax(1) == Yv[s:s + 4096]).sum().item()
        line = f"{ep},{time.perf_counter() - t0:.0f},{tot_loss / n:.4f},{tot_acc / n:.4f},{correct / len(Yv):.4f}"
        log.write(line + "\n")
        log.flush()
        print(f"[{a.id}] epoch {ep}: loss {tot_loss / n:.3f} train_acc {tot_acc / n:.3f} "
              f"val_acc {correct / len(Yv):.3f} t={time.perf_counter() - t0:.0f}s", flush=True)
    log.close()
    torch.save(model.state_dict(), out / "model.pt")
    cfg = {"algorithm": "behaviour_cloning", "network": f"cnn_depth{a.depth}_hidden{a.hidden}",
           "encoding": "one_hot", "reward": "none (supervised)", **extra_cfg,
           "samples": int(len(Y)), "teacher_mean_score": float(np.mean(scores)),
           "epochs": a.epochs}
    (out / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    (out / "run_info.json").write_text(json.dumps({
        "algorithm": cfg["algorithm"], "network": cfg["network"], "environment_steps": int(len(Y)),
        "completed_episodes": n_games, "truncated_episodes": 0,
        "seconds": time.perf_counter() - t0}, indent=2), encoding="utf-8")
    run_eval(BCAgent(model), f"bc_{a.id}", OUT_ROOT / f"{a.id}_eval", training_config=cfg,
             note="argmax of masked CNN logits (behaviour-cloned from n-tuple teacher)")


if __name__ == "__main__":
    main()
