"""
AMF behavior model — plain-Python extraction of the published, validated
synthetic AMF model (temporal load, M/M/c resource coupling, anomaly engine).

This module keeps the AMF *behavior* physics (load + capacity -> KPIs, temporal
variation, anomalies) as a live, callable model for the RL environment. The
offline dataset-generation wrapper from the original notebook is intentionally
NOT included.

Section 1: constants + StatUtils (math foundation).
"""
from __future__ import annotations
import math
from typing import Dict, Tuple
import numpy as np
from scipy.stats import nbinom

# ----------------------------------------------------------------------
# Global constants (calibrated; 3GPP-grounded)
# ----------------------------------------------------------------------
STEP_MIN       = 15            # PM slot (minutes)
HURST_EXPONENT = 0.75          # long-range dependence
MU_SRV         = 120.0         # base calibration constant (effective per-server rate = MU_SRV * vcpus)

# Per-slice CPU weight multipliers (eMBB reference = 1.0)
SLICE_CPU_MULT: Dict[str, float] = {"eMBB": 1.00, "mMTC": 0.55, "URLLC": 1.35}

# Per-slice UE context memory (MB per active UE)
SLICE_MEM_PER_UE_MB: Dict[str, float] = {"eMBB": 0.18, "mMTC": 0.06, "URLLC": 0.28}  # realistic UE-context size (MB): security+session+mobility state

# Per-slice control-plane latency baseline (ms), Log-Normal CV, and SLA (ms)
SLICE_LAT_PARAMS: Dict[str, Dict[str, float]] = {
    "eMBB":  {"base_ms": 1.0, "cv": 0.30, "sla_ms": 100.0},
    "mMTC":  {"base_ms": 2.0, "cv": 0.50, "sla_ms": 6000.0},
    "URLLC": {"base_ms": 0.5, "cv": 0.15, "sla_ms": 5.0},
}

# Default slice population mix (overridden per operator)
SERVICE_MIX = {"eMBB": 0.70, "mMTC": 0.20, "URLLC": 0.10}


class StatUtils:
    """Stateless statistical utilities (caller manages the RNG)."""

    @staticmethod
    def sample_nb(mean: float, k: float, rng: np.random.RandomState) -> int:
        """Negative-Binomial draw: Var = mean + mean^2/k. k->inf => Poisson."""
        mean = max(mean, 0.0)
        if mean < 1e-9:
            return 0
        p = k / (k + mean)
        return int(nbinom.rvs(n=k, p=p, random_state=rng))

    @staticmethod
    def sample_lognormal_ms(mean_ms: float, cv: float, rng: np.random.RandomState) -> float:
        """Log-Normal latency sample."""
        if mean_ms <= 0:
            return 0.0
        sigma2 = math.log(1.0 + cv ** 2)
        mu_ln  = math.log(mean_ms) - sigma2 / 2.0
        return float(rng.lognormal(mu_ln, math.sqrt(sigma2)))

    @staticmethod
    def erlang_c(c: int, rho: float) -> float:
        """Erlang-C P(wait>0) for an M/M/c queue (stable recursion)."""
        rho = min(max(rho, 1e-9), 0.999_999)
        a = c * rho
        sum_term = 0.0
        term = 1.0
        for k in range(1, c):
            term *= a / k
            sum_term += term
        sum_term += 1.0
        top = (a ** c) / math.factorial(c) / (1.0 - rho)
        return top / (sum_term + top) if (sum_term + top) > 0 else 1.0

    @staticmethod
    def mmc_sojourn(lam: float, mu: float, c: int) -> Tuple[float, float, float]:
        """M/M/c mean sojourn T_s (s), waiting W_q (s), utilisation rho.
        T_s = W_q + 1/mu,  W_q = C(c,rho)/(c*mu - lam)."""
        lam = max(lam, 1e-9)
        rho = min(max(lam / (c * mu), 1e-9), 0.999_999)
        C  = StatUtils.erlang_c(c, rho)
        Wq = C / max(c * mu - lam, 1e-9)
        Ts = Wq + 1.0 / mu
        return Ts, Wq, rho

    @staticmethod
    def fractional_gaussian_noise(n: int, H: float, rng: np.random.RandomState) -> np.ndarray:
        """Approximate fGn via spectral method. H in (0.5,1) => long-range dependence."""
        f = np.fft.rfftfreq(n)
        f[0] = 1.0
        psd = f ** (-(2 * H - 1))
        psd[0] = 0.0
        phases = rng.uniform(0.0, 2.0 * np.pi, len(psd))
        spec = np.sqrt(psd) * np.exp(1j * phases)
        noise = np.fft.irfft(spec, n=n)
        return (noise - noise.mean()) / (noise.std() + 1e-9)

    @staticmethod
    def garch_volatility(n: int, omega: float, alpha: float, beta: float,
                         rng: np.random.RandomState) -> np.ndarray:
        """GARCH(1,1) conditional std sequence (volatility clustering)."""
        h = np.zeros(n)
        eps = rng.standard_normal(n)
        h[0] = 1.0
        for t in range(1, n):
            h[t] = omega + alpha * (eps[t - 1] ** 2) * h[t - 1] + beta * h[t - 1]
        return np.sqrt(np.clip(h, 1e-9, None))

    @staticmethod
    def sigmoid_ramp(elapsed_h: float, total_h: float, ramp_h: float) -> float:
        """Sigmoid onset/recovery envelope for anomaly intensity, in [0,1]."""
        if total_h <= 0:
            return 0.0
        k = 9.0 / max(ramp_h, 1e-3)
        onset = 1.0 / (1.0 + math.exp(-k * (elapsed_h - ramp_h / 2.0)))
        remaining_h = total_h - elapsed_h
        recovery = 1.0 / (1.0 + math.exp(-k * (remaining_h - ramp_h / 2.0)))
        return float(np.clip(min(onset, recovery), 0.0, 1.0))


# ----------------------------------------------------------------------
# Section 2: TemporalEngine — diurnal / day-of-week / fGn / GARCH load curves
# ----------------------------------------------------------------------
from datetime import datetime, timedelta


class TemporalEngine:
    """Produces normalised traffic load lambda_tilde(t) in [0,1].

    lambda(t) = clip[ D(t,cls) * DoW(t) * (1 + 0.15*fGn) * (0.85 + 0.15*GARCH) ]
    Combines class-specific diurnal shape, day-of-week modulation, long-range
    dependence (fGn), and volatility clustering (GARCH).
    """

    def __init__(self, seed: int, H: float = HURST_EXPONENT, step_min: int = STEP_MIN):
        self.rng = np.random.RandomState(seed)
        self.H = H
        self.step_min = step_min

    @staticmethod
    def _gaussian_peak(h: np.ndarray, center: float, sigma: float, height: float) -> np.ndarray:
        return height * np.exp(-((h - center) ** 2) / (2.0 * sigma ** 2))

    def diurnal_shape(self, hours: np.ndarray, cls: str = "eMBB",
                      is_weekend: bool = False) -> np.ndarray:
        """Class-specific dual-peak diurnal shape, normalised to [0,1]."""
        base = 0.10 + 0.03 * np.sin(2 * np.pi * hours / 24.0)
        if not is_weekend:
            if cls == "eMBB":
                base += self._gaussian_peak(hours, 9.5, 2.6, 0.48)
                base += self._gaussian_peak(hours, 17.0, 3.7, 0.60)
            elif cls == "mMTC":
                base = 0.55 + 0.15 * np.sin(2 * np.pi * hours / 24.0)
                base += 0.08 * (1 + 0.5 * np.sin(2 * np.pi * hours))
            elif cls == "URLLC":
                base += self._gaussian_peak(hours, 10.0, 3.0, 0.35)
                base += self._gaussian_peak(hours, 15.0, 2.5, 0.25)
        else:
            if cls == "eMBB":
                base += self._gaussian_peak(hours, 12.0, 3.5, 0.50)
                base += self._gaussian_peak(hours, 20.0, 3.0, 0.65)
                base += self._gaussian_peak(hours, 0.5, 1.5, 0.15)
            elif cls == "mMTC":
                base = 0.48 + 0.12 * np.sin(2 * np.pi * hours / 24.0)
                base += 0.06 * (1 + 0.5 * np.sin(2 * np.pi * hours))
            elif cls == "URLLC":
                base += self._gaussian_peak(hours, 10.0, 4.0, 0.15)
                base += self._gaussian_peak(hours, 18.0, 3.0, 0.12)
        base = np.clip(base, 0.05, None)
        return base / base.max()

    @staticmethod
    def dow_factor(dow: int, proc: str = "reg") -> float:
        """Day-of-week multiplier. Mon=0..Sun=6."""
        if dow in (5, 6):
            return {"handover": 0.65, "paging": 0.88, "reg": 0.80, "pdu": 0.85}.get(proc, 0.85)
        return {"handover": 1.10}.get(proc, 1.00)

    def build_load_curve(self, n: int, start_dt: datetime,
                         cls: str = "eMBB", proc: str = "reg") -> np.ndarray:
        """Full n-slot normalised load curve lambda_tilde(t)."""
        sm = self.step_min
        slot_h = np.array([
            (start_dt + timedelta(minutes=i * sm + sm / 2)).hour
            + (start_dt + timedelta(minutes=i * sm + sm / 2)).minute / 60.0
            for i in range(n)
        ]) % 24.0
        dows = np.array([(start_dt + timedelta(minutes=i * sm)).weekday() for i in range(n)])
        is_weekend_arr = np.array([(d in (5, 6)) for d in dows])
        h24 = np.arange(24, dtype=float)
        shape_wkday = self.diurnal_shape(h24, cls, is_weekend=False)
        shape_wkend = self.diurnal_shape(h24, cls, is_weekend=True)
        hidx = np.floor(slot_h).astype(int) % 24
        hidx_next = (hidx + 1) % 24
        frac = slot_h - np.floor(slot_h)
        base = np.where(
            is_weekend_arr,
            shape_wkend[hidx] * (1 - frac) + shape_wkend[hidx_next] * frac,
            shape_wkday[hidx] * (1 - frac) + shape_wkday[hidx_next] * frac,
        )
        base *= np.array([self.dow_factor(d, proc) for d in dows])
        base *= (1.0 + 0.15 * StatUtils.fractional_gaussian_noise(n, self.H, self.rng))
        garch = StatUtils.garch_volatility(n, 0.05, 0.15, 0.80, self.rng)
        garch /= garch.mean()
        base *= (0.85 + 0.15 * garch)
        return np.clip(base, 0.05, 1.0)


# ----------------------------------------------------------------------
# Section 3: ResourceModel — live per-step  (load + capacity) -> KPIs
# ----------------------------------------------------------------------
# This is the closed-loop physics: given the offered load at a step and the
# agent-controlled capacity (n_instances), compute observable KPIs. Distilled
# from the published generator's M/M/c CPU-latency coupling; kept fast/steppable.

# --- VOLUME-BASED anomaly model ---
# An anomaly is an unexpected VOLUME spike of continuous magnitude m (>=1.0 = normal).
# Magnitude drives resource stress PROPORTIONALLY; a "lean" tilts it toward CPU (signaling)
# or MEMORY (contexts) or balanced. This centers the "detect abnormal volume -> act" thesis:
# the agent must recognize the spike (via the anomaly detector) and scale proportionally.
def volume_anomaly(magnitude: float, lean: str = "balanced") -> Dict[str, float]:
    """Map a continuous volume magnitude (1.0=normal, up to ~4.0=severe) + lean to
    resource multipliers {cpu, mem, lat, succ, req}."""
    m = max(1.0, float(magnitude))
    x = m - 1.0                              # excess over normal
    # base proportional stress (both resources rise with volume)
    cpu_gain, mem_gain = 0.55, 0.55
    if lean == "cpu":    cpu_gain, mem_gain = 0.85, 0.30   # signaling storm: CPU-heavy
    elif lean == "mem":  cpu_gain, mem_gain = 0.30, 0.85   # context surge: memory-heavy
    req = 1.0 + 0.9 * x                       # signaling volume drives request rate
    cpu = 1.0 + cpu_gain * x
    mem = 1.0 + mem_gain * x
    lat = 1.0 + 0.5 * x
    succ = float(max(0.4, 1.0 - 0.18 * x))
    return {"cpu": cpu, "mem": mem, "lat": lat, "succ": succ, "req": req}

NO_ANOM = {"cpu": 1.0, "mem": 1.0, "lat": 1.0, "succ": 1.0, "req": 1.0}


class ResourceModel:
    """Live per-step AMF resource model. Maps offered load + capacity -> KPIs.

    Capacity: M/M/v per instance, v=vcpus, mu_s=MU_SRV*v per server.
    The agent changes n_instances -> mu -> KPIs respond (the closed loop).
    """

    def __init__(self, vcpus_per_amf: int = 8, mem_max_mb: float = 24576.0,
                 service_mix: Dict[str, float] | None = None,
                 peak_events_per_ue_bh: float = 35.0):
        self.vcpus = int(vcpus_per_amf)
        self.mem_max_mb = float(mem_max_mb)
        self.mix = dict(service_mix) if service_mix else dict(SERVICE_MIX)
        # peak busy-hour events per UE (calibrates load-> absolute event rate)
        self.peak_bh = float(peak_events_per_ue_bh)
        self.step_min = STEP_MIN

    def _blended(self, key: str) -> float:
        """Mix-weighted per-slice constant (cpu mult / mem-per-ue / sla)."""
        if key == "cpu_mult":
            return sum(self.mix[c] * SLICE_CPU_MULT[c] for c in self.mix)
        if key == "mem_per_ue":
            return sum(self.mix[c] * SLICE_MEM_PER_UE_MB[c] for c in self.mix)
        if key == "lat_base":
            return sum(self.mix[c] * SLICE_LAT_PARAMS[c]["base_ms"] for c in self.mix)
        if key == "sla_ms":
            # SLA weighted toward the strictest present slice (URLLC dominates cost)
            return sum(self.mix[c] * SLICE_LAT_PARAMS[c]["sla_ms"] for c in self.mix)
        raise KeyError(key)

    def step_kpis(self, load: float, n_instances: int, num_ues: int,
                  anom: Dict[str, float] | None = None,
                  rng: np.random.RandomState | None = None) -> Dict[str, float]:
        """Compute KPIs for one slot.

        load        : normalised offered load in [0,1] (from TemporalEngine)
        n_instances : current live AMF instances (agent-controlled capacity)
        num_ues     : operator UE population
        anom        : intensity multipliers {cpu,mem,lat,succ,req} (or None)
        """
        if rng is None:
            rng = np.random.RandomState()
        if anom is None:
            anom = NO_ANOM
        n_instances = max(1, int(n_instances))

        # --- offered event rate (events/s), scaled by load and anomaly 'req' ---
        events_bh = self.peak_bh * load * anom["req"] * num_ues   # events this busy-hour-equiv
        lam_s = events_bh / 3600.0                                # events/s offered
        lam_per_inst = lam_s / n_instances

        # --- capacity (M/M/c service rate) ---
        mu = MU_SRV * self.vcpus                                  # per-server rate in M/M/v queue (mu_s = MU_SRV * v)
        # aggregate M/M/c across the instance pool (c = vcpus per instance)
        Ts, Wq, rho = StatUtils.mmc_sojourn(lam_per_inst, mu, self.vcpus)

        # --- CPU utilisation (%) ---
        cpu = min(1.0, rho) * 100.0 * self._blended("cpu_mult") * anom["cpu"]
        cpu = float(np.clip(cpu + rng.normal(0.0, 1.2), 0.5, 99.5))

        # --- latency (ms): queue wait + processing base ---
        lat_queue = Wq * 1000.0 * anom["lat"]
        lat_proc = StatUtils.sample_lognormal_ms(self._blended("lat_base") * anom["lat"], 0.3, rng)
        latency = float(lat_queue + lat_proc)

        # --- memory (% of ceiling): UE CONTEXTS held in the AMF ---
        # Memory holds registered-UE contexts (security/session/mobility state).
        # It is POPULATION-driven (not instantaneous signaling rate like CPU) and
        # only mildly load-modulated (contexts persist -> "sticky"). Adding instances
        # expands the memory pool, so scale-out relieves memory; scale-in raises it.
        registered_frac = 0.55 + 0.45 * load     # 55% baseline registered + load-driven active
        context_ues = num_ues * registered_frac
        mem_pool_mb = self.mem_max_mb * n_instances          # per-instance RAM pool
        mem_mb = context_ues * self._blended("mem_per_ue") * anom["mem"]
        mem_pct = float(np.clip(100.0 * mem_mb / mem_pool_mb, 0.5, 99.5))

        # --- success rate ---
        succ = float(np.clip(0.999 * anom["succ"], 0.01, 1.0))

        # --- outage flag: CPU/queue saturation OR memory exhaustion (OOM) ---
        # Memory exhaustion is a REAL failure mode: when the AMF cannot hold new UE
        # contexts (~full memory), it rejects registrations -> effective outage, and
        # risks OOM-kills. Onset is probabilistic near the ceiling (not a hard cliff)
        # so memory pressure is a learnable gradient the controller must manage.
        cpu_outage = (rho >= 0.999 or cpu >= 99.0)
        # memory OOM: rises from ~88% (mild reject risk) to certain by ~98%
        oom_p = float(np.clip((mem_pct - 88.0) / 10.0, 0.0, 1.0))
        mem_outage = (rng.random() < oom_p)
        outage = 1.0 if (cpu_outage or mem_outage) else 0.0

        return {
            "cpu": cpu, "mem": mem_pct, "latency": latency,
            "succ": succ, "rho": float(rho), "wq_ms": Wq * 1000.0,
            "outage": outage, "sla_ms": self._blended("sla_ms"),
        }
