"""
AMFEnv — Gymnasium environment for autonomous AMF degradation mitigation.

Closed loop:
  reset() precomputes the exogenous demand (load + events) for the episode.
  step(a): apply action -> update capacity -> compute KPIs (ResourceModel) ->
           update degradation accumulator h -> anomaly score -> reward.

Actions (3, horizontal-only):
  0 no-op | 1 scale-out (+1 instance, or recover failed) | 2 scale-in (-1 idle instance)

Observation: KPI vector + deltas + capacity/action context + anomaly score.
info dict carries 'event_type' each step (for per-event-type metrics).
"""
from __future__ import annotations
from typing import Dict, Optional, Tuple
import numpy as np
import gymnasium as gym
from gymnasium import spaces

from src.amf_model.model import ResourceModel
from src.env.demand import build_episode_demand, EpisodeDemand
from src.env.anomaly_detector import EWMAAnomalyDetector

NOOP, SCALE_OUT, SCALE_IN = 0, 1, 2
N_ACTIONS = 3


class AMFEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, operator: Dict, env_cfg: Optional[Dict] = None):
        super().__init__()
        cfg = env_cfg or {}
        # operator profile
        self.name = operator.get("name", "op")
        self.num_ues = int(operator["num_ues"])
        self.mix = dict(operator["service_mix"])
        self.base_instances = int(operator.get("base_instances", 2))
        self.vcpus = int(operator.get("vcpus_per_amf", 8))
        self.event_rates = dict(operator.get("event_rates", {"reg_flood": 2, "latency_surge": 1}))

        # episode / dynamics config
        self.n_steps = int(cfg.get("n_steps", 96))               # 24h at 15-min
        self.max_extra = max(2, int(np.ceil(0.5 * self.base_instances)))
        self.max_instances = self.base_instances + self.max_extra
        self.kappa = float(cfg.get("kappa", 0.25))               # degradation rate
        self.theta_mean = float(cfg.get("theta_mean", 0.85))     # tipping threshold (hidden)
        self.theta_std = float(cfg.get("theta_std", 0.03))

        # reward weights
        self.w_out = float(cfg.get("w_out", 100.0))
        self.w_sla = float(cfg.get("w_sla", 3.0))
        self.w_deg = float(cfg.get("w_deg", 6.0))
        self.w_cap = float(cfg.get("w_cap", 1.2))
        self.c_act = float(cfg.get("c_act", 0.1))

        # cooldown: min steps between consecutive scaling actions.
        # 0 = no cooldown (original). 3 = matched to threshold controller.
        self.cooldown = int(cfg.get("cooldown", 0))

        self.resource = ResourceModel(vcpus_per_amf=self.vcpus, service_mix=self.mix)

        # observation: [cpu, mem, lat, succ, rho,  d_cpu, d_lat,  h_proxy,
        #               n_extra_frac, since_action, anomaly_score, n_failed_frac] = 12
        self.obs_dim = 12
        self.observation_space = spaces.Box(low=-5.0, high=5.0, shape=(self.obs_dim,), dtype=np.float32)
        self.action_space = spaces.Discrete(N_ACTIONS)

        self.detector = EWMAAnomalyDetector(n_features=4, alpha=0.1, warmup=8)
        self._rng = np.random.RandomState()
        self.demand: Optional[EpisodeDemand] = None

    # ------------------------------------------------------------------
    def reset(self, *, seed: Optional[int] = None, options=None):
        super().reset(seed=seed)
        if seed is None:
            seed = int(np.random.randint(0, 2**31 - 1))
        self._rng = np.random.RandomState(seed)

        self.demand = build_episode_demand(
            self.n_steps, seed=seed, service_mix=self.mix,
            event_rates=self.event_rates, step_min=15,
        )
        self.t = 0
        self.n_instances = self.base_instances
        self.n_extra = 0
        self.n_failed = 0
        self.h = 0.0                                  # degradation accumulator (hidden)
        self.theta = float(np.clip(self._rng.normal(self.theta_mean, self.theta_std), 0.6, 0.98))
        self._since_action = 0
        self._cooldown_remaining = 0
        self._prev = {"cpu": 0.0, "latency": 0.0}
        self.detector.reset()

        obs, _ = self._observe(action=NOOP, kpis=self._compute_kpis(), event_type="none")
        return obs, {"event_type": "none"}

    # ------------------------------------------------------------------
    def _compute_kpis(self) -> Dict[str, float]:
        load = float(self.demand.load[self.t])
        etype, anom, is_fail = self.demand.schedule.active_at(self.t)
        live = max(1, self.n_instances - self.n_failed)
        kpis = self.resource.step_kpis(load, live, self.num_ues, anom=anom, rng=self._rng)
        kpis["event_type"] = etype
        kpis["is_failure"] = is_fail
        return kpis

    def _observe(self, action: int, kpis: Dict[str, float], event_type: str):
        d_cpu = kpis["cpu"] - self._prev["cpu"]
        d_lat = kpis["latency"] - self._prev["latency"]
        # anomaly detector on the core KPI vector
        score = self.detector.update(np.array([kpis["cpu"], kpis["mem"], kpis["latency"], kpis["succ"]*100]))
        obs = np.array([
            kpis["cpu"] / 100.0,
            kpis["mem"] / 100.0,
            np.tanh(kpis["latency"] / 50.0),
            kpis["succ"],
            kpis["rho"],
            np.tanh(d_cpu / 20.0),
            np.tanh(d_lat / 20.0),
            self.h,                                   # h proxy (agent sees accumulated, not theta)
            self.n_extra / max(1, self.max_extra),
            min(self._since_action / 10.0, 1.0),
            np.tanh(score / 5.0),
            self.n_failed / max(1, self.base_instances),
        ], dtype=np.float32)
        return obs, score

    # ------------------------------------------------------------------
    def step(self, action: int):
        action = int(action)

        # --- cooldown enforcement ---
        if self.cooldown > 0 and action != NOOP and self._cooldown_remaining > 0:
            action = NOOP

        act_cost = 0.0 if action == NOOP else self.c_act

        # --- apply action ---
        if action == SCALE_OUT:
            # scale-out first RECOVERS a failed instance (fills the capacity gap),
            # otherwise ADDS an extra instance. Failure recovery folds into scale-out.
            if self.n_failed > 0:
                self.n_failed -= 1                    # restore a failed instance
            elif self.n_extra < self.max_extra:
                self.n_extra += 1
                self.n_instances += 1
            if self.cooldown > 0:
                self._cooldown_remaining = self.cooldown
        elif action == SCALE_IN:
            if self.n_extra > 0:
                self.n_extra -= 1
                self.n_instances -= 1
            if self.cooldown > 0:
                self._cooldown_remaining = self.cooldown

        self._since_action = 0 if action != NOOP else self._since_action + 1

        if self._cooldown_remaining > 0:
            self._cooldown_remaining -= 1

        # --- exogenous failure injection for this step ---
        etype, anom, is_fail = self.demand.schedule.active_at(self.t)
        if is_fail and self.n_failed < self.n_instances - 1:
            self.n_failed += 1

        # --- compute KPIs given current capacity ---
        kpis = self._compute_kpis()

        # --- degradation accumulator (hidden dynamics) ---
        rho = kpis["rho"]
        self.h = float(np.clip(self.h + self.kappa * (rho - self.theta), 0.0, 1.0))

        # --- outage: explicit KPI outage OR degradation past hidden threshold ---
        outage = 1.0 if (kpis["outage"] > 0.5 or self.h >= 1.0) else 0.0
        sla_violation = 1.0 if kpis["latency"] > kpis["sla_ms"] else 0.0

        # --- reward ---
        reward = -(
            self.w_out * outage
            + self.w_sla * sla_violation
            + self.w_deg * self.h
            + self.w_cap * self.n_extra
            + act_cost
        )

        obs, score = self._observe(action, kpis, etype)
        self._prev = {"cpu": kpis["cpu"], "latency": kpis["latency"]}

        self.t += 1
        terminated = False
        truncated = self.t >= self.n_steps
        info = {
            "event_type": etype, "outage": outage, "sla_violation": sla_violation,
            "cpu": kpis["cpu"], "latency": kpis["latency"], "h": self.h,
            "n_instances": self.n_instances, "n_extra": self.n_extra,
            "n_failed": self.n_failed, "anomaly_score": score,
        }
        return obs, float(reward), terminated, truncated, info
