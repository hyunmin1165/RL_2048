"""Prototype P2xx: policy-gradient fixes for the starter REINFORCE.

Registers extra agent classes in rl2048's registry at runtime (no source edits) and trains them with
the SHARED rl2048 train loop (train.train), then evaluates in-process with the shared evaluate loop.

Variants:
  reinforce        : starter REINFORCE (control, same budget)
  reinforce_norm   : returns standardized within each episode (episode-mean baseline)
  reinforce_critic : REINFORCE with a learned state-value baseline (separate MLP critic);
                     advantage = G_t - V(s_t), standardized; critic fit by MSE on G_t.

Usage: python pg_variants.py ID VARIANT [key=value config overrides ...]
"""
import sys
import json
import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

from eval_custom import run_eval, RL2048
import agents.registry as registry
from agents.reinforce_agent import ReinforceAgent, discounted_returns
from models import MLP
from encoders import input_channels
from settings import Config
from train import train


class ReinforceNorm(ReinforceAgent):
    def _batch(self):
        tr = self.trajectory
        states = self.encode_batch([t.state for t in tr])
        masks = torch.as_tensor(np.stack([t.action_mask for t in tr]), device=self.device)
        actions = torch.tensor([t.action for t in tr], device=self.device)
        returns = torch.as_tensor(discounted_returns([t.reward for t in tr], self.config.gamma),
                                  device=self.device)
        weights = self.config.gamma ** torch.arange(len(tr), device=self.device)
        return states, masks, actions, returns, weights

    def _finish(self, loss, extra=None):
        if not torch.isfinite(loss):
            raise FloatingPointError("loss is not finite")
        self.updates += 1
        self.trajectory = []
        self.ready = False
        out = {"loss": float(loss.item()), "updates": self.updates}
        out.update(extra or {})
        return out

    def learn(self):
        if not self.ready:
            return {}
        states, masks, actions, returns, weights = self._batch()
        adv = (returns - returns.mean()) / (returns.std() + 1e-8)
        self.model.train()
        logits = self.model(states).masked_fill(~masks, -torch.inf)
        dist = Categorical(logits=logits)
        loss = -(weights * adv.detach() * dist.log_prob(actions)).sum()
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.grad_clip)
        self.optimizer.step()
        return self._finish(loss, {"entropy": float(dist.entropy().mean().item())})


class ReinforceCritic(ReinforceNorm):
    def __init__(self, config):
        super().__init__(config)
        self.critic = MLP(input_channels(config), config.hidden_units, 1).to(self.device)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=config.learning_rate)

    def learn(self):
        if not self.ready:
            return {}
        states, masks, actions, returns, weights = self._batch()
        values = self.critic(states).squeeze(1)
        adv = returns - values.detach()
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        self.model.train()
        logits = self.model(states).masked_fill(~masks, -torch.inf)
        dist = Categorical(logits=logits)
        loss = -(weights * adv * dist.log_prob(actions)).sum()
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.grad_clip)
        self.optimizer.step()
        v_loss = torch.nn.functional.mse_loss(values, returns)
        self.critic_opt.zero_grad()
        v_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.critic.parameters(), self.config.grad_clip)
        self.critic_opt.step()
        return self._finish(loss, {"critic_loss": float(v_loss.item()),
                                   "entropy": float(dist.entropy().mean().item())})

    def save(self, path):
        super().save(path)
        payload = torch.load(path, weights_only=True)
        payload["critic"] = self.critic.state_dict()
        torch.save(payload, path)


registry.AGENTS["reinforce_norm"] = ReinforceNorm
registry.AGENTS["reinforce_critic"] = ReinforceCritic


def parse(v):
    try:
        return json.loads(v)
    except json.JSONDecodeError:
        return v


if __name__ == "__main__":
    run_id, variant, *overrides = sys.argv[1:]
    out = RL2048 / "outputs" / "exp" / run_id
    cfg = dict(algorithm=variant, network="mlp", encoding="log2", output_dir=str(out))
    cfg.update({k: parse(v) for k, v in (o.split("=", 1) for o in overrides)})
    config = Config(**cfg).validate()
    agent = train(config)
    agent.model.eval()
    run_eval(agent, f"{variant}_{run_id}", RL2048 / "outputs" / "exp" / f"{run_id}_eval",
             training_config=config.to_dict(), note="argmax of masked policy logits (same as starter REINFORCE)")
