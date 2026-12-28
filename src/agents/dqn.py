"""
DQN agent (off-policy). Q-network + replay buffer + target network + epsilon-greedy.
Exposes get_weights/set_weights (via BaseAgent) for Flower federation.
"""
from __future__ import annotations
from collections import deque
from typing import Dict
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.agents.base import BaseAgent, MLP


class ReplayBuffer:
    def __init__(self, capacity: int = 50_000):
        self.buf = deque(maxlen=capacity)

    def push(self, s, a, r, s2, done):
        self.buf.append((s, a, r, s2, done))

    def sample(self, batch: int):
        items = random.sample(self.buf, batch)
        s, a, r, s2, d = zip(*items)
        return (np.array(s, dtype=np.float32), np.array(a), np.array(r, dtype=np.float32),
                np.array(s2, dtype=np.float32), np.array(d, dtype=np.float32))

    def __len__(self):
        return len(self.buf)


class DQNAgent(BaseAgent):
    def __init__(self, obs_dim: int, n_actions: int, hp: Dict | None = None, device: str = "cpu"):
        super().__init__()
        hp = hp or {}
        self.n_actions = n_actions
        self.device = torch.device(device)
        self.gamma = float(hp.get("gamma", 0.99))
        self.lr = float(hp.get("lr", 1e-3))
        self.batch = int(hp.get("batch", 64))
        self.eps = float(hp.get("eps_start", 1.0))
        self.eps_end = float(hp.get("eps_end", 0.05))
        self.eps_decay = float(hp.get("eps_decay", 0.995))
        self.target_update = int(hp.get("target_update", 200))
        self.warmup = int(hp.get("warmup", 500))

        self.mu_p = float(hp.get("mu_p", 0.0))
        hidden = tuple(hp.get("hidden", (128, 128)))
        self.model = MLP(obs_dim, n_actions, hidden).to(self.device)
        self.target = MLP(obs_dim, n_actions, hidden).to(self.device)
        self.target.load_state_dict(self.model.state_dict())
        self.opt = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        self.buffer = ReplayBuffer(int(hp.get("buffer", 50_000)))
        self._step = 0

    @torch.no_grad()
    def act(self, obs: np.ndarray, greedy: bool = False) -> int:
        if (not greedy) and random.random() < self.eps:
            return random.randrange(self.n_actions)
        q = self.model(torch.tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0))
        return int(q.argmax(dim=1).item())

    def observe(self, s, a, r, s2, done):
        self.buffer.push(s, a, r, s2, done)

    def train_step(self):
        if len(self.buffer) < max(self.warmup, self.batch):
            return None
        s, a, r, s2, d = self.buffer.sample(self.batch)
        s = torch.tensor(s, device=self.device)
        a = torch.tensor(a, device=self.device).long().unsqueeze(1)
        r = torch.tensor(r, device=self.device).unsqueeze(1)
        s2 = torch.tensor(s2, device=self.device)
        d = torch.tensor(d, device=self.device).unsqueeze(1)

        q = self.model(s).gather(1, a)
        with torch.no_grad():
            q_next = self.target(s2).max(dim=1, keepdim=True)[0]
            target = r + self.gamma * q_next * (1.0 - d)
        loss = F.smooth_l1_loss(q, target) + self.proximal_loss()
        self.opt.zero_grad(); loss.backward(); self.opt.step()

        self._step += 1
        if self._step % self.target_update == 0:
            self.target.load_state_dict(self.model.state_dict())
        return float(loss.item())

    def decay_epsilon(self):
        self.eps = max(self.eps_end, self.eps * self.eps_decay)


class DoubleDQNAgent(DQNAgent):
    """Double DQN (van Hasselt et al. 2016): decouples action SELECTION (online net) from
    EVALUATION (target net), reducing Q-value overestimation. Identical to DQNAgent except
    the target computation below. Same interface -> drops into all existing scripts."""
    def train_step(self):
        if len(self.buffer) < max(self.warmup, self.batch):
            return None
        s, a, r, s2, d = self.buffer.sample(self.batch)
        s = torch.tensor(s, device=self.device)
        a = torch.tensor(a, device=self.device).long().unsqueeze(1)
        r = torch.tensor(r, device=self.device).unsqueeze(1)
        s2 = torch.tensor(s2, device=self.device)
        d = torch.tensor(d, device=self.device).unsqueeze(1)
        q = self.model(s).gather(1, a)
        with torch.no_grad():
            next_actions = self.model(s2).argmax(dim=1, keepdim=True)   # ONLINE net selects
            q_next = self.target(s2).gather(1, next_actions)            # TARGET net evaluates
            target = r + self.gamma * q_next * (1.0 - d)
        loss = F.smooth_l1_loss(q, target) + self.proximal_loss()
        self.opt.zero_grad(); loss.backward(); self.opt.step()
        self._step += 1
        if self._step % self.target_update == 0:
            self.target.load_state_dict(self.model.state_dict())
        return float(loss.item())
