"""
Reusable local training + evaluation loops, shared by all regimes and the Flower client.
Algorithm-agnostic: works with the DQN or PPO agent via a small dispatch.
"""
from __future__ import annotations
from typing import Dict, Tuple
import numpy as np

from src.env.amf_env import AMFEnv


def train_local_episodes(agent, env: AMFEnv, n_episodes: int, seed_base: int = 0) -> Dict:
    """Train `agent` on `env` for n_episodes. Returns summary metrics.
    Dispatches on agent type (DQN = per-step replay; PPO = per-episode rollout update)."""
    is_ppo = agent.__class__.__name__ == "PPOAgent"
    returns = []
    for ep in range(n_episodes):
        obs, _ = env.reset(seed=seed_base + ep)
        done = False; ep_r = 0.0
        while not done:
            a = agent.act(obs)
            obs2, r, term, trunc, info = env.step(a)
            done = term or trunc
            if is_ppo:
                agent.store(r, float(done))
            else:
                agent.observe(obs, a, r, obs2, float(done))
                agent.train_step()
            obs = obs2; ep_r += r
        if is_ppo:
            agent.update(last_val=0.0)
        else:
            agent.decay_epsilon()
        returns.append(ep_r)
    return {"mean_return": float(np.mean(returns)), "n_episodes": n_episodes, "episode_returns": returns}


def evaluate(agent, env: AMFEnv, n_episodes: int, seed_base: int = 10_000) -> Dict:
    """Greedy evaluation. Collects per-event-type metrics for the knowledge-transfer analysis."""
    from src.env.events import EVENT_TYPES
    per_event = {et: {"steps": 0, "outage": 0.0, "sla": 0.0} for et in EVENT_TYPES}
    returns = []; total_outage = 0.0; total_sla = 0.0; total_steps = 0; total_extra = 0.0
    for ep in range(n_episodes):
        obs, _ = env.reset(seed=seed_base + ep)
        done = False; ep_r = 0.0
        while not done:
            a = agent.act(obs, greedy=True)
            obs, r, term, trunc, info = env.step(a)
            done = term or trunc
            ep_r += r
            et = info["event_type"]
            per_event[et]["steps"] += 1
            per_event[et]["outage"] += info["outage"]
            per_event[et]["sla"] += info["sla_violation"]
            total_outage += info["outage"]; total_sla += info["sla_violation"]
            total_extra += info["n_extra"]; total_steps += 1
        returns.append(ep_r)
    # rates
    for et in per_event:
        s = max(1, per_event[et]["steps"])
        per_event[et]["outage_rate"] = per_event[et]["outage"] / s
        per_event[et]["sla_rate"] = per_event[et]["sla"] / s
    return {
        "mean_return": float(np.mean(returns)),
        "outage_rate": total_outage / max(1, total_steps),
        "sla_rate": total_sla / max(1, total_steps),
        "avg_extra": total_extra / max(1, total_steps),
        "per_event": per_event,
    }
