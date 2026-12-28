"""
Flower client wrapping one operator's agent + environment.

fit()      : receive global weights -> train locally on THIS operator's env -> return weights
evaluate() : receive global weights -> greedy eval -> return loss + per-event metrics

Uses the real Flower NumPyClient interface so aggregation is done by Flower's
strategies (FedAvg / FedProx), not a hand-rolled loop.
"""
from __future__ import annotations
from typing import Dict, List, Tuple
import numpy as np
from flwr.client import NumPyClient

from src.env.amf_env import AMFEnv, N_ACTIONS
from src.agents.dqn import DQNAgent, DoubleDQNAgent
from src.agents.ppo import PPOAgent
from src.federation.train_loop import train_local_episodes, evaluate


def make_agent(algo: str, hp: Dict | None = None):
    if algo == "dqn":
        return DQNAgent(obs_dim=12, n_actions=N_ACTIONS, hp=hp or {})
    elif algo == "ddqn":
        return DoubleDQNAgent(obs_dim=12, n_actions=N_ACTIONS, hp=hp or {})
    elif algo == "ppo":
        return PPOAgent(obs_dim=12, n_actions=N_ACTIONS, hp=hp or {})
    raise ValueError(f"unknown algo {algo}")


class OperatorClient(NumPyClient):
    def __init__(self, operator: Dict, env_cfg: Dict, algo: str = "dqn",
                 local_episodes: int = 25, hp: Dict | None = None, seed: int = 0):
        self.operator = operator
        self.env_cfg = env_cfg
        self.algo = algo
        self.local_episodes = local_episodes
        self.seed = seed
        self.agent = make_agent(algo, hp)
        self.env = AMFEnv(operator, env_cfg)
        self.env.resource.peak_bh = float(env_cfg.get("peak_bh", 180))
        self._round = 0

    def get_parameters(self, config=None) -> List[np.ndarray]:
        return self.agent.get_weights()

    def set_parameters(self, parameters: List[np.ndarray]):
        self.agent.set_weights(parameters)

    def fit(self, parameters, config) -> Tuple[List[np.ndarray], int, Dict]:
        self.set_parameters(parameters)
        self.agent.store_global_weights()  # FedProx: snapshot global params before local training
        seed_base = self.seed * 100000 + self._round * 1000
        summary = train_local_episodes(self.agent, self.env, self.local_episodes, seed_base=seed_base)
        self._round += 1
        # num_examples = local_episodes (weights aggregation weighting)
        return self.get_parameters(), self.local_episodes, {"mean_return": summary["mean_return"], "episode_returns": summary["episode_returns"]}
    def evaluate(self, parameters, config) -> Tuple[float, int, Dict]:
        self.set_parameters(parameters)
        ev = evaluate(self.agent, self.env, n_episodes=15, seed_base=7_000_000 + self.seed)
        # Flower expects (loss, num_examples, metrics). Use negative return as "loss".
        loss = -ev["mean_return"]
        metrics = {
            "outage_rate": ev["outage_rate"],
            "sla_rate": ev["sla_rate"],
            "flood_outage": ev["per_event"].get("reg_flood", {}).get("outage_rate", 0.0),
            "flood_steps": ev["per_event"].get("reg_flood", {}).get("steps", 0),
        }
        return float(loss), 15, metrics
