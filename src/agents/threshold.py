"""
Threshold-based autoscaler baseline for AMF degradation mitigation.

A reactive rule-based controller that scales based on CPU and memory
utilization thresholds. Same act() interface as DQN/PPO agents so it
drops into the existing evaluation pipeline without modification.

Design follows the external review recommendation: straightforward
hysteresis thresholds, same scaling limits and evaluation conditions
as the RL agents. Thresholds are tuned on validation scenarios
(seeds 8_000_000+), NOT on the held-out stress test (seeds 4_000_000+).
"""
from __future__ import annotations
import numpy as np

from src.env.amf_env import NOOP, SCALE_OUT, SCALE_IN


class ThresholdController:
    """Rule-based threshold autoscaler with hysteresis.

    Observation vector indices (from AMFEnv._observe):
      0: cpu_util    = kpis["cpu"] / 100.0      (CPU fraction, 0-1)
      1: mem_util    = kpis["mem"] / 100.0      (memory fraction, 0-1)
      4: rho         = server utilization        (0-1)
      7: h           = degradation accumulator   (0-1)
      10: anomaly    = tanh(score / 5.0)         (anomaly score, ~0-1)

    Hysteresis: the dead zone between scale-out thresholds (high)
    and scale-in thresholds (low) prevents oscillation without
    requiring an explicit cooldown timer.
    """

    def __init__(self,
                 cpu_high: float = 0.75,
                 mem_high: float = 0.80,
                 cpu_low: float = 0.40,
                 mem_low: float = 0.50,
                 cooldown_steps: int = 3):
        self.cpu_high = cpu_high
        self.mem_high = mem_high
        self.cpu_low = cpu_low
        self.mem_low = mem_low
        self.cooldown_steps = cooldown_steps
        self._steps_since_scale = cooldown_steps  # allow immediate first action

    def act(self, obs: np.ndarray, greedy: bool = True) -> int:
        """Select scaling action based on thresholds.

        Parameters
        ----------
        obs : array of shape (12,), normalized observation from AMFEnv
        greedy : bool, accepted for API compatibility (ignored)

        Returns
        -------
        int : action (0=NOOP, 1=SCALE_OUT, 2=SCALE_IN)
        """
        cpu = float(obs[0])
        mem = float(obs[1])

        # Cooldown: skip scaling if acted recently
        if self._steps_since_scale < self.cooldown_steps:
            self._steps_since_scale += 1
            return NOOP

        # Scale-out: high utilization
        if cpu > self.cpu_high or mem > self.mem_high:
            self._steps_since_scale = 0
            return SCALE_OUT

        # Scale-in: low utilization (both must be low)
        if cpu < self.cpu_low and mem < self.mem_low:
            self._steps_since_scale = 0
            return SCALE_IN

        # Dead zone: do nothing
        self._steps_since_scale += 1
        return NOOP

    def reset(self):
        """Reset between episodes."""
        self._steps_since_scale = self.cooldown_steps

    # --- Compatibility with RL agent interface ---
    def get_weights(self):
        return []

    def set_weights(self, w):
        pass
