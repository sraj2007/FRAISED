"""
Personalized DQN (FedPer-style): the network BODY (shared feature layers) is federated,
while the HEAD (final layer) stays PRIVATE per operator. This lets each operator keep a
locally-adapted output while sharing transferable degradation-response knowledge.

Addresses the asymmetric-harm finding (federation hurts larger operators): the private
head prevents a strong operator's output from being dragged to the federated average.
Ref: Arivazhagan et al. 2019 (FedPer); Jin et al. 2022 (personalized FedRL via private layers).
"""
from __future__ import annotations
from typing import Dict, List
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import deque
import random

from src.agents.dqn import ReplayBuffer


class BodyHeadQNet(nn.Module):
    """Q-network split into a shared BODY and a private HEAD."""
    def __init__(self, obs_dim, n_actions, hidden=(128, 128)):
        super().__init__()
        # body = all but the last layer (shared/federated)
        self.body = nn.Sequential(
            nn.Linear(obs_dim, hidden[0]), nn.ReLU(),
            nn.Linear(hidden[0], hidden[1]), nn.ReLU(),
        )
        # head = final layer (private/personalized)
        self.head = nn.Linear(hidden[1], n_actions)

    def forward(self, x):
        return self.head(self.body(x))


class PersonalizedDQNAgent:
    """DQN whose get/set weights only expose the BODY (head stays private)."""
    def __init__(self, obs_dim, n_actions, hp: Dict | None = None, device="cpu"):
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
        hidden = tuple(hp.get("hidden", (128, 128)))

        self.model = BodyHeadQNet(obs_dim, n_actions, hidden).to(self.device)
        self.target = BodyHeadQNet(obs_dim, n_actions, hidden).to(self.device)
        self.target.load_state_dict(self.model.state_dict())
        self.opt = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        self.buffer = ReplayBuffer(int(hp.get("buffer", 50_000)))
        self._step = 0

    # --- ONLY the body is shared with Flower ---
    def get_weights(self) -> List[np.ndarray]:
        return [p.detach().cpu().numpy() for p in self.model.body.parameters()]

    def set_weights(self, weights: List[np.ndarray]):
        for p, w in zip(self.model.body.parameters(), weights):
            p.data = torch.tensor(w, dtype=p.dtype, device=p.device)

    @torch.no_grad()
    def act(self, obs, greedy=False):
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
        s = torch.tensor(s, device=self.device); a = torch.tensor(a, device=self.device).long().unsqueeze(1)
        r = torch.tensor(r, device=self.device).unsqueeze(1); s2 = torch.tensor(s2, device=self.device)
        d = torch.tensor(d, device=self.device).unsqueeze(1)
        q = self.model(s).gather(1, a)
        with torch.no_grad():
            q_next = self.target(s2).max(dim=1, keepdim=True)[0]
            target = r + self.gamma * q_next * (1.0 - d)
        loss = F.smooth_l1_loss(q, target)
        self.opt.zero_grad(); loss.backward(); self.opt.step()
        self._step += 1
        if self._step % self.target_update == 0:
            self.target.load_state_dict(self.model.state_dict())
        return float(loss.item())

    def decay_epsilon(self):
        self.eps = max(self.eps_end, self.eps * self.eps_decay)
