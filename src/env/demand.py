"""
Per-episode demand precompute (exogenous, agent-independent) — layer (A).

At episode reset, build the whole realistic exogenous stream once:
  - the offered load curve lambda(t) over the episode (TemporalEngine)
  - the event schedule (degradation events + failures)

This is fixed for the episode (seed-reproducible). The agent cannot change it;
it only reacts to it. This is what keeps the environment fast AND lets an oracle-free
evaluation stay reproducible.
"""
from __future__ import annotations
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Dict
import numpy as np

from src.amf_model.model import TemporalEngine, STEP_MIN
from src.env.events import sample_event_schedule, EventSchedule


@dataclass
class EpisodeDemand:
    load: np.ndarray            # normalised offered load per step, shape (n_steps,)
    schedule: EventSchedule     # scheduled events for the episode
    n_steps: int
    start_dt: datetime
    step_min: int


def build_episode_demand(n_steps: int, seed: int,
                         service_mix: Dict[str, float],
                         event_rates: Dict[str, float],
                         step_min: int = STEP_MIN,
                         start_dt: datetime | None = None) -> EpisodeDemand:
    """Precompute the exogenous stream for one episode.

    The blended load curve is a mix-weighted combination of the per-service-class
    diurnal shapes, so an operator's traffic mix shapes its demand profile.
    """
    rng = np.random.RandomState(seed)
    if start_dt is None:
        # random start day so episodes see different weekday/weekend contexts
        start_dt = datetime(2024, 1, 1) + timedelta(days=int(rng.randint(0, 28)))

    eng = TemporalEngine(seed=seed, step_min=step_min)

    # mix-weighted load curve across the operator's service classes
    load = np.zeros(n_steps)
    for cls, frac in service_mix.items():
        if frac <= 0:
            continue
        load += frac * eng.build_load_curve(n_steps, start_dt, cls=cls, proc="reg")
    load = np.clip(load, 0.05, 1.0)

    schedule = sample_event_schedule(n_steps, rng, event_rates)
    return EpisodeDemand(load=load, schedule=schedule, n_steps=n_steps,
                         start_dt=start_dt, step_min=step_min)
