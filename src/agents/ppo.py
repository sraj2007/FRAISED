"""
PPO agent (on-policy, actor-critic, clipped objective + GAE).
Includes advantage normalization (key for stability — absent in the old untuned runs).
Exposes get_weights/set_weights (via BaseAgent) for Flower federation.
"""
from __future__ import annotations
from typing import Dict, List
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.agents.base import BaseAgent


class ActorCritic(nn.Module):
    def __init__(self, obs_dim: int, n_actions: int, hidden=(128, 128)):
        super().__init__()
        layers = []; last = obs_dim
        for h in hidden:
            layers += [nn.Linear(last, h), nn.Tanh()]
            last = h
        self.trunk = nn.Sequential(*layers)
        self.pi = nn.Linear(last, n_actions)
        self.v = nn.Linear(last, 1)

    def forward(self, x):
        z = self.trunk(x)
        return self.pi(z), self.v(z)


class PPOAgent(BaseAgent):
    def __init__(self, obs_dim: int, n_actions: int, hp: Dict | None = None, device: str = "cpu"):
        super().__init__()
        hp = hp or {}
        self.n_actions = n_actions
        self.device = torch.device(device)
        self.gamma = float(hp.get("gamma", 0.99))
        self.lam = float(hp.get("gae_lambda", 0.95))
        self.clip = float(hp.get("clip", 0.2))
        self.lr = float(hp.get("lr", 3e-4))
        self.epochs = int(hp.get("epochs", 4))
        self.minibatch = int(hp.get("minibatch", 64))
        self.ent_coef = float(hp.get("entropy_coef", 0.01))
        self.vf_coef = float(hp.get("value_coef", 0.5))

        self.mu_p = float(hp.get("mu_p", 0.0))
        hidden = tuple(hp.get("hidden", (128, 128)))
        self.model = ActorCritic(obs_dim, n_actions, hidden).to(self.device)
        self.opt = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        self._reset_rollout()

    def _reset_rollout(self):
        self.obs_buf: List = []; self.act_buf: List = []; self.logp_buf: List = []
        self.rew_buf: List = []; self.val_buf: List = []; self.done_buf: List = []

    @torch.no_grad()
    def act(self, obs: np.ndarray, greedy: bool = False):
        o = torch.tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        logits, val = self.model(o)
        dist = torch.distributions.Categorical(logits=logits)
        if greedy:
            a = logits.argmax(dim=1)
        else:
            a = dist.sample()
        self._last = (obs, int(a.item()), float(dist.log_prob(a).item()), float(val.item()))
        return int(a.item())

    def store(self, reward: float, done: float):
        obs, a, logp, val = self._last
        self.obs_buf.append(obs); self.act_buf.append(a); self.logp_buf.append(logp)
        self.rew_buf.append(reward); self.val_buf.append(val); self.done_buf.append(done)

    def _gae(self, last_val: float):
        rew = np.array(self.rew_buf, dtype=np.float32)
        val = np.array(self.val_buf + [last_val], dtype=np.float32)
        done = np.array(self.done_buf, dtype=np.float32)
        adv = np.zeros_like(rew); gae = 0.0
        for t in reversed(range(len(rew))):
            delta = rew[t] + self.gamma * val[t + 1] * (1 - done[t]) - val[t]
            gae = delta + self.gamma * self.lam * (1 - done[t]) * gae
            adv[t] = gae
        ret = adv + val[:-1]
        return adv, ret

    def update(self, last_val: float = 0.0):
        if len(self.rew_buf) == 0:
            return None
        adv, ret = self._gae(last_val)
        # advantage normalization (stability)
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        obs = torch.tensor(np.array(self.obs_buf), dtype=torch.float32, device=self.device)
        act = torch.tensor(self.act_buf, dtype=torch.long, device=self.device)
        old_logp = torch.tensor(self.logp_buf, dtype=torch.float32, device=self.device)
        adv_t = torch.tensor(adv, dtype=torch.float32, device=self.device)
        ret_t = torch.tensor(ret, dtype=torch.float32, device=self.device)

        n = len(self.rew_buf); idx = np.arange(n)
        for _ in range(self.epochs):
            np.random.shuffle(idx)
            for start in range(0, n, self.minibatch):
                b = idx[start:start + self.minibatch]
                logits, val = self.model(obs[b])
                dist = torch.distributions.Categorical(logits=logits)
                logp = dist.log_prob(act[b])
                ratio = torch.exp(logp - old_logp[b])
                s1 = ratio * adv_t[b]
                s2 = torch.clamp(ratio, 1 - self.clip, 1 + self.clip) * adv_t[b]
                pi_loss = -torch.min(s1, s2).mean()
                v_loss = F.mse_loss(val.squeeze(-1), ret_t[b])
                ent = dist.entropy().mean()
                loss = pi_loss + self.vf_coef * v_loss - self.ent_coef * ent + self.proximal_loss()
                self.opt.zero_grad(); loss.backward(); self.opt.step()

        self._reset_rollout()
        return float(loss.item())
