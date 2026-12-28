"""
Common stress-test evaluator: evaluates any agent on a fixed scenario that GUARANTEES
sufficient events of each type, so per-event-type performance is measurable for every
operator -- including on event types it rarely sees in training (its blind spots).

This is what makes the knowledge-transfer heatmap (Fig 3) measurable: train on the
operator's own distribution, evaluate on this common stress test.

v2: Added resource metrics (n_instances, n_extra, scaling_actions) for the
    operational-efficiency analysis required by external review.
"""
from __future__ import annotations
from typing import Dict
import numpy as np

from src.env.amf_env import AMFEnv, NOOP, SCALE_OUT, SCALE_IN
from src.env.events import EVENT_TYPES


# A stress test forces high rates of EVERY event type so all are well-sampled.
STRESS_EVENT_RATES = {"reg_flood": 3, "latency_surge": 2, "handover_storm": 2, "context_surge": 3, "instance_fail": 2}


def stress_evaluate(agent, operator: Dict, env_cfg: Dict,
                    n_episodes: int = 30, seed_base: int = 4_000_000) -> Dict:
    """Evaluate `agent` (controlling `operator`'s AMF) on the common stress test.

    Returns overall + per-event-type outage/SLA rates + resource metrics.
    Resource metrics: avg instances, avg extra, scaling action counts.
    """
    # If agent has a reset method (e.g., ThresholdController), call it per episode
    has_reset = hasattr(agent, 'reset') and callable(getattr(agent, 'reset'))

    # operator keeps its capacity/mix, but the stress test overrides event exposure
    op_stress = dict(operator)
    op_stress["event_rates"] = dict(STRESS_EVENT_RATES)
    env = AMFEnv(op_stress, env_cfg)
    env.resource.peak_bh = float(env_cfg.get("peak_bh", 180))

    per_event = {et: {"steps": 0, "outage": 0.0, "sla": 0.0} for et in EVENT_TYPES}
    tot_out = tot_sla = tot_steps = 0.0
    returns = []

    # Resource metrics accumulators
    total_instances = 0.0
    total_extra = 0.0
    total_failed = 0.0
    action_counts = {NOOP: 0, SCALE_OUT: 0, SCALE_IN: 0}

    for ep in range(n_episodes):
        if has_reset:
            agent.reset()
        obs, info = env.reset(seed=seed_base + ep)
        done = False; ep_r = 0.0
        while not done:
            a = agent.act(obs, greedy=True)
            obs, r, term, trunc, info = env.step(a)
            done = term or trunc; ep_r += r

            # Per-event metrics
            et = info["event_type"]
            per_event[et]["steps"] += 1
            per_event[et]["outage"] += info["outage"]
            per_event[et]["sla"] += info["sla_violation"]
            tot_out += info["outage"]; tot_sla += info["sla_violation"]; tot_steps += 1

            # Resource metrics
            total_instances += info["n_instances"]
            total_extra += info["n_extra"]
            total_failed += info["n_failed"]
            action_counts[a] = action_counts.get(a, 0) + 1

        returns.append(ep_r)

    for et in per_event:
        s = max(1, per_event[et]["steps"])
        per_event[et]["outage_rate"] = per_event[et]["outage"] / s
        per_event[et]["sla_rate"] = per_event[et]["sla"] / s

    n = max(1, tot_steps)
    return {
        "mean_return": float(np.mean(returns)),
        "outage_rate": tot_out / n,
        "sla_rate": tot_sla / n,
        "per_event": per_event,
        # Resource metrics
        "avg_instances": total_instances / n,
        "avg_extra": total_extra / n,
        "avg_failed": total_failed / n,
        "scale_out_count": action_counts.get(SCALE_OUT, 0),
        "scale_in_count": action_counts.get(SCALE_IN, 0),
        "noop_count": action_counts.get(NOOP, 0),
        "scale_actions_per_episode": (action_counts.get(SCALE_OUT, 0) +
                                       action_counts.get(SCALE_IN, 0)) / max(1, n_episodes),
    }
