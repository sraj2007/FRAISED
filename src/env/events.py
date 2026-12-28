"""
Event system: degradation events + instance failures, with per-step tagging.

Event types (traffic-mapped):
  - reg_flood      : registration storm  (hits mMTC-heavy operators hardest)
  - latency_surge  : latency degradation (hits URLLC-heavy operators hardest)
  - handover_storm : mobility surge      (hits VoNR/eMBB mobility hardest)
  - instance_fail  : an AMF instance goes down (capacity drops; recover via drain-replace)
  - none           : normal operation

Each event carries a sigmoid-ramped intensity and maps to anomaly {cpu,mem,lat,succ,req}
multipliers from the model's INTENSITY_TABLE. Every step is TAGGED with its active event
type so metrics can be broken down per event type (knowledge-transfer analysis).
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, List, Optional
import numpy as np

from src.amf_model.model import volume_anomaly, NO_ANOM, StatUtils

EVENT_TYPES = ["none", "reg_flood", "latency_surge", "handover_storm", "context_surge", "instance_fail"]

# map our event types to the model's anomaly intensity categories
# Each event type maps to a RESOURCE LEAN for the volume-anomaly model.
# The core axis is VOLUME MAGNITUDE (how big the unexpected spike is); the lean tilts
# the stress toward CPU (signaling) or MEMORY (contexts).
EVENT_LEAN = {
    "reg_flood":      "cpu",        # registration/signaling storm -> CPU-heavy
    "latency_surge":  "balanced",   # general load surge
    "handover_storm": "cpu",        # mobility signaling -> CPU-heavy
    "context_surge":  "mem",        # UE-context growth -> MEMORY-heavy
    "instance_fail":  None,
    "none":           None,
}


@dataclass
class ScheduledEvent:
    etype: str
    start_step: int
    duration_steps: int
    severity: str = "moderate"     # kept for compat; magnitude is the real axis
    magnitude: float = 2.0         # VOLUME magnitude of the spike (1.0=normal .. ~4.0=severe)
    ramp_steps: int = 2

    def intensity_at(self, step: int) -> float:
        """Sigmoid-ramped intensity in [0,1] over the event's lifetime."""
        if step < self.start_step or step >= self.start_step + self.duration_steps:
            return 0.0
        elapsed_h = (step - self.start_step)
        total_h = self.duration_steps
        return StatUtils.sigmoid_ramp(elapsed_h, total_h, self.ramp_steps)


class EventSchedule:
    """Holds the per-episode scheduled events (precomputed, agent-independent)."""

    def __init__(self, events: Optional[List[ScheduledEvent]] = None):
        self.events = events or []

    def active_at(self, step: int):
        """Return (event_type, anomaly_factors, is_failure) for this step.
        If multiple overlap, the highest-intensity one wins."""
        best = None
        best_intensity = 0.0
        for ev in self.events:
            inten = ev.intensity_at(step)
            if inten > best_intensity:
                best_intensity = inten
                best = ev
        if best is None or best_intensity <= 0.0:
            return "none", dict(NO_ANOM), False

        if best.etype == "instance_fail":
            return "instance_fail", dict(NO_ANOM), True

        lean = EVENT_LEAN.get(best.etype)
        if lean is None:
            return best.etype, dict(NO_ANOM), False
        # effective magnitude ramps up via the sigmoid intensity (gradual/sudden onset)
        eff_mag = 1.0 + (best.magnitude - 1.0) * best_intensity
        factors = volume_anomaly(eff_mag, lean)
        return best.etype, factors, False


def sample_event_schedule(n_steps: int, rng: np.random.RandomState,
                          event_rates: Dict[str, float],
                          severity_mix=("mild", "moderate", "severe")) -> EventSchedule:
    """Sample a per-episode event schedule.
    event_rates: expected number of each event type over the episode.
    """
    events: List[ScheduledEvent] = []
    for etype, rate in event_rates.items():
        if etype == "none" or rate <= 0:
            continue
        n_ev = rng.poisson(rate)
        for _ in range(n_ev):
            dur = int(rng.randint(3, 12))          # 45 min .. 3 h at 15-min slots
            start = int(rng.randint(0, max(1, n_steps - dur)))
            # VOLUME magnitude: lognormal-ish -> mostly mild spikes, occasional severe.
            mag = float(1.0 + rng.gamma(shape=2.0, scale=0.7))   # ~1.5-4+, right-skewed
            mag = min(mag, 4.5)
            events.append(ScheduledEvent(etype, start, dur, magnitude=mag))
    return EventSchedule(events)
