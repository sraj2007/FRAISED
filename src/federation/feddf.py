"""
FRAISED: Federated Dataset-Free Distillation for Reinforcement Learning.

Adapts FedDF (Lin et al. 2020, NeurIPS, arXiv 2006.07242) to federated RL
for autonomous AMF degradation mitigation.

Implementation uses Flower's Strategy interface: FedDFStrategy subclasses
FedAvg and overrides aggregate_fit() with server-side ensemble distillation
on SYNTHETIC proxy states. All client logic uses Flower's NumPyClient
(OperatorClient). Gymnasium for the RL environments.

Architecture (per round):
  1. Server distributes global model to all clients  (Flower)
  2. Each client trains locally on its Gymnasium AMFEnv  (data stays local)
  3. Clients return updated weights via Flower's fit()
  4. FedDFStrategy.aggregate_fit():
     a. Builds ensemble of all client models
     b. Computes consensus soft policy on synthetic proxy states:
          pi_bar(a|s) = (1/K) sum_k softmax(Q_k(s) / tau)
     c. Distils consensus into global model via KL divergence
  5. Distilled global model distributed to clients for next round

Privacy: identical to FedAvg — clients share model weights only;
  proxy states are synthetic/server-side, not from any operator's traffic.
Advantage: preserves specialized skills where FedAvg's parameter-averaging
  destroys them (Jin et al. 2022, arXiv 2204.02634).

Citations:
  Lin et al. 2020, "Ensemble Distillation for Robust Model Fusion in FL"
  Rusu et al. 2016, "Policy Distillation" (arXiv 1511.06295)
  Hinton et al. 2015, "Distilling the Knowledge in a Neural Network"
  Jin et al. 2022, "FedRL with Environment Heterogeneity"
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple, Union
import numpy as np
import torch
import torch.nn.functional as F

from flwr.common import (
    FitRes, Status, Code, Scalar,
    ndarrays_to_parameters, parameters_to_ndarrays, Parameters,
)
from flwr.server.strategy import FedAvg
from flwr.server.client_proxy import ClientProxy

from src.agents.base import MLP
from src.agents.dqn import DQNAgent, DoubleDQNAgent
from src.env.amf_env import AMFEnv
from src.federation.flower_client import OperatorClient
from src.federation.train_loop import train_local_episodes
from src.eval.stress_test import stress_evaluate


# -----------------------------------------------------------------------
#  1.  Synthetic proxy-state generator (server-side, no real operator data)
# -----------------------------------------------------------------------

def generate_proxy_states(n_states: int = 500, seed: int = 42) -> np.ndarray:
    """Generate synthetic states spanning the AMF operating space.

    Stratified into normal / stressed / anomalous regions so the ensemble's
    specialised behaviours (flood handling, OOM recovery) are elicited during
    server-side distillation.

    Observation vector (12-dim, matches Gymnasium AMFEnv):
      [cpu, mem, latency_tanh, succ, rho, d_cpu, d_lat, h_proxy,
       n_extra_frac, since_action, anomaly_score, n_failed_frac]

    Privacy: generated on the SERVER from domain knowledge of observation
    ranges — no operator traffic is used.
    """
    rng = np.random.RandomState(seed)
    n_normal    = n_states * 2 // 5                        # 40 %
    n_stressed  = n_states * 3 // 10                       # 30 %
    n_anomalous = n_states - n_normal - n_stressed         # 30 %

    def _sample(n, ranges):
        return np.column_stack(
            [rng.uniform(lo, hi, size=n).astype(np.float32) for lo, hi in ranges]
        )

    #                      cpu       mem       lat_t     succ      rho
    #                      d_cpu     d_lat     h_prx     n_ext     since
    #                      anom      n_fail
    normal = _sample(n_normal, [
        (0.10, 0.60), (0.10, 0.55), (0.00, 0.25), (0.90, 1.00), (0.10, 0.60),
        (-0.10, 0.10), (-0.10, 0.10), (0.60, 1.00), (0.00, 0.30), (0.00, 0.50),
        (0.00, 1.00), (0.00, 0.00),
    ])
    stressed = _sample(n_stressed, [
        (0.55, 1.00), (0.50, 1.00), (0.20, 0.70), (0.60, 0.95), (0.55, 1.00),
        (0.00, 0.30), (0.00, 0.25), (0.00, 0.50), (0.00, 0.50), (0.00, 1.00),
        (2.00, 6.00), (0.00, 0.20),
    ])
    anomalous = _sample(n_anomalous, [
        (0.70, 1.00), (0.70, 1.00), (0.40, 1.00), (0.30, 0.80), (0.80, 1.00),
        (0.05, 0.40), (0.05, 0.35), (0.00, 0.30), (0.00, 0.60), (0.00, 1.00),
        (3.00, 8.00), (0.10, 0.60),
    ])

    states = np.concatenate([normal, stressed, anomalous], axis=0)
    rng.shuffle(states)
    return states


# -----------------------------------------------------------------------
#  2.  Server-side ensemble distillation (core algorithm)
# -----------------------------------------------------------------------

def _ensemble_soft_policy(models: List[MLP], states_t: torch.Tensor,
                          temperature: float) -> torch.Tensor:
    """Consensus soft policy: pi_bar(a|s) = (1/K) sum_k softmax(Q_k(s)/tau)."""
    with torch.no_grad():
        pols = [F.softmax(m(states_t) / temperature, dim=1) for m in models]
        return torch.stack(pols).mean(dim=0)


def compute_policy_divergence(client_weights: List[List[np.ndarray]],
                             proxy_states: np.ndarray,
                             obs_dim: int, n_actions: int,
                             hidden: tuple = (128, 128),
                             temperature: float = 2.0,
                             device: str = "cpu") -> Dict:
    """Compute pairwise KL divergence between client policies on proxy states.

    Measures how much clients have specialised (diverged). High divergence
    indicates heterogeneous environments drove different policies — the
    setting where FedAvg fails and FedDF excels.

    Returns:
        dict with 'mean_kl' (scalar), 'pairwise' (list of (i,j,kl) tuples)
    """
    dev = torch.device(device)
    states_t = torch.tensor(proxy_states, dtype=torch.float32, device=dev)

    # Build models and compute soft policies
    policies = []
    for cw in client_weights:
        m = MLP(obs_dim, n_actions, hidden).to(dev)
        for p, w in zip(m.parameters(), cw):
            p.data = torch.tensor(w, dtype=p.dtype, device=dev)
        m.eval()
        with torch.no_grad():
            pi = F.softmax(m(states_t) / temperature, dim=1)
        policies.append(pi)

    # Pairwise symmetric KL: 0.5 * (KL(p||q) + KL(q||p))
    # Clamp to avoid log(0)
    eps = 1e-8
    pairwise = []
    for i in range(len(policies)):
        for j in range(i + 1, len(policies)):
            pi = policies[i].clamp(min=eps)
            pj = policies[j].clamp(min=eps)
            kl_ij = F.kl_div(pi.log(), pj, reduction="batchmean").item()
            kl_ji = F.kl_div(pj.log(), pi, reduction="batchmean").item()
            sym_kl = 0.5 * (kl_ij + kl_ji)
            pairwise.append((i, j, sym_kl))

    mean_kl = float(np.mean([kl for _, _, kl in pairwise])) if pairwise else 0.0
    return {"mean_kl": mean_kl, "pairwise": pairwise}


def server_distill(client_weights: List[List[np.ndarray]],
                   proxy_states: np.ndarray,
                   obs_dim: int,
                   n_actions: int,
                   hidden: tuple = (128, 128),
                   temperature: float = 2.0,
                   distill_lr: float = 1e-3,
                   distill_epochs: int = 50,
                   distill_batch: int = 128,
                   global_weights: Optional[List[np.ndarray]] = None,
                   device: str = "cpu") -> List[np.ndarray]:
    """Distil ensemble of client models into a single global model.

    FedDF server-side aggregation (replaces weight-averaging):
      1. Load each client's weights into a temporary model (the ensemble)
      2. Compute consensus soft policy on synthetic proxy states
      3. Train global model to match via KL divergence
      4. Return distilled global-model weights
    """
    dev = torch.device(device)

    # Build ensemble from client weights
    ensemble: List[MLP] = []
    for cw in client_weights:
        m = MLP(obs_dim, n_actions, hidden).to(dev)
        for p, w in zip(m.parameters(), cw):
            p.data = torch.tensor(w, dtype=p.dtype, device=dev)
        m.eval()
        ensemble.append(m)

    # Consensus policy on proxy states
    states_t = torch.tensor(proxy_states, dtype=torch.float32, device=dev)
    target_pi = _ensemble_soft_policy(ensemble, states_t, temperature)

    # Initialise global model (warm-start from previous, or ensemble mean)
    gm = MLP(obs_dim, n_actions, hidden).to(dev)
    if global_weights is not None:
        for p, w in zip(gm.parameters(), global_weights):
            p.data = torch.tensor(w, dtype=p.dtype, device=dev)
    else:
        avg = [np.mean([cw[i] for cw in client_weights], axis=0)
               for i in range(len(client_weights[0]))]
        for p, w in zip(gm.parameters(), avg):
            p.data = torch.tensor(w, dtype=p.dtype, device=dev)

    # Distil: minimise KL(target_pi || student_pi) over proxy states
    gm.train()
    opt = torch.optim.Adam(gm.parameters(), lr=distill_lr)
    n = len(proxy_states)
    final_loss = 0.0

    for ep in range(distill_epochs):
        idx = torch.randperm(n)
        ep_loss = 0.0; n_batches = 0
        for start in range(0, n, distill_batch):
            bi = idx[start:start + distill_batch]
            log_student = F.log_softmax(gm(states_t[bi]) / temperature, dim=1)
            loss = F.kl_div(log_student, target_pi[bi], reduction="batchmean")
            opt.zero_grad(); loss.backward(); opt.step()
            ep_loss += loss.item(); n_batches += 1
        final_loss = ep_loss / max(1, n_batches)

    gm.eval()
    weights = [p.detach().cpu().numpy() for p in gm.parameters()]
    return weights, final_loss


# -----------------------------------------------------------------------
#  3.  Flower Strategy: FedDFStrategy (subclasses FedAvg)
# -----------------------------------------------------------------------

class _CID(ClientProxy):
    """Minimal ClientProxy for manual-loop usage of Flower strategies."""
    def __init__(self, cid: str):
        super().__init__(cid)
    def get_properties(self, ins, timeout=None):
        raise NotImplementedError
    def get_parameters(self, ins, timeout=None):
        raise NotImplementedError
    def fit(self, ins, timeout=None):
        raise NotImplementedError
    def evaluate(self, ins, timeout=None):
        raise NotImplementedError
    def reconnect(self, ins, timeout=None):
        raise NotImplementedError


class FedDFStrategy(FedAvg):
    """FedDF (Lin et al. 2020) adapted to RL via Flower's Strategy interface.

    Inherits all client selection / distribution / evaluation logic from
    FedAvg.  Overrides aggregate_fit() to replace weight-averaging with
    server-side ensemble distillation on synthetic proxy states.

    Usage:
        strategy = FedDFStrategy(
            obs_dim=12, n_actions=3, proxy_states=proxy,
            initial_parameters=..., fraction_fit=1.0, ...
        )
    then use with Flower's server loop or manual round loop.
    """

    def __init__(self, *,
                 obs_dim: int,
                 n_actions: int,
                 proxy_states: np.ndarray,
                 hidden: tuple = (128, 128),
                 temperature: float = 2.0,
                 distill_lr: float = 1e-3,
                 distill_epochs: int = 50,
                 distill_batch: int = 128,
                 **kwargs):
        super().__init__(**kwargs)
        self.obs_dim = obs_dim
        self.n_actions = n_actions
        self.hidden = hidden
        self.proxy_states = proxy_states
        self.temperature = temperature
        self.distill_lr = distill_lr
        self.distill_epochs = distill_epochs
        self.distill_batch = distill_batch
        self._prev_global: Optional[List[np.ndarray]] = None

    def aggregate_fit(
        self,
        server_round: int,
        results: List[Tuple[ClientProxy, FitRes]],
        failures: List[Union[Tuple[ClientProxy, FitRes], BaseException]],
    ) -> Tuple[Optional[Parameters], Dict[str, Scalar]]:
        """Replace FedAvg's weighted-average with ensemble distillation."""
        if not results:
            return None, {}

        # Extract per-client weights from Flower FitRes
        client_weights = [
            parameters_to_ndarrays(res.parameters) for _, res in results
        ]

        # Server-side distillation (returns weights + KL loss)
        distilled, distill_loss = server_distill(
            client_weights=client_weights,
            proxy_states=self.proxy_states,
            obs_dim=self.obs_dim,
            n_actions=self.n_actions,
            hidden=self.hidden,
            temperature=self.temperature,
            distill_lr=self.distill_lr,
            distill_epochs=self.distill_epochs,
            distill_batch=self.distill_batch,
            global_weights=self._prev_global,
        )
        self._prev_global = distilled

        # Aggregate metrics from clients (informational)
        metrics_agg: Dict[str, Scalar] = {}
        total_n = sum(res.num_examples for _, res in results)
        if total_n > 0:
            ret_sum = sum(
                res.num_examples * res.metrics.get("mean_return", 0.0)
                for _, res in results
            )
            metrics_agg["mean_return"] = float(ret_sum / total_n)
        metrics_agg["distill_loss"] = float(distill_loss)

        return ndarrays_to_parameters(distilled), metrics_agg


# -----------------------------------------------------------------------
#  4.  FRAISED runner (uses OperatorClient + FedDFStrategy)
# -----------------------------------------------------------------------

def _make_agent(obs_dim: int, n_actions: int, algo: str = "dqn",
                hp: Dict | None = None, device: str = "cpu"):
    if algo == "ddqn":
        return DoubleDQNAgent(obs_dim, n_actions, hp=hp, device=device)
    elif algo == "ppo":
        from src.agents.ppo import PPOAgent
        return PPOAgent(obs_dim, n_actions, hp=hp, device=device)
    return DQNAgent(obs_dim, n_actions, hp=hp, device=device)


def run_feddf(operators: List[Dict], env_cfg: Dict,
              algo: str = "dqn",
              rounds: int = 10,
              local_episodes: int = 25,
              hp: Dict | None = None,
              seed: int = 0,
              n_proxy: int = 500,
              temperature: float = 2.0,
              distill_lr: float = 1e-3,
              distill_epochs: int = 50,
              distill_batch: int = 128,
              eval_episodes: int = 30,
              verbose: bool = True) -> Dict:
    """Federated training with FRAISED server-side ensemble distillation.

    Uses Flower's Strategy (FedDFStrategy) + NumPyClient (OperatorClient)
    interfaces.  Drop-in replacement for run_federated().

    Returns dict with: history, global_weights, final_metrics, proxy_states.
    """
    hp = hp or {}
    hidden = tuple(hp.get("hidden", (128, 128)))

    # Build Flower clients (one per operator)
    clients = [
        OperatorClient(op, env_cfg, algo=algo,
                       local_episodes=local_episodes, hp=hp, seed=seed)
        for op in operators
    ]

    # Shared initialisation
    init_w = clients[0].get_parameters()
    for c in clients:
        c.set_parameters(init_w)

    obs_dim = 12
    n_actions = clients[0].env.action_space.n

    # Synthetic proxy states (server-side, generated once)
    proxy_states = generate_proxy_states(n_states=n_proxy, seed=seed + 9999)

    # Flower Strategy
    strategy = FedDFStrategy(
        obs_dim=obs_dim,
        n_actions=n_actions,
        hidden=hidden,
        proxy_states=proxy_states,
        temperature=temperature,
        distill_lr=distill_lr,
        distill_epochs=distill_epochs,
        distill_batch=distill_batch,
        initial_parameters=ndarrays_to_parameters(init_w),
        fraction_fit=1.0,
        fraction_evaluate=1.0,
        min_fit_clients=len(operators),
        min_evaluate_clients=len(operators),
        min_available_clients=len(operators),
    )

    global_w = init_w
    history: List[Dict] = []

    for rnd in range(rounds):
        # ---- Phase 1: local training via Flower clients ----
        fit_results: List[Tuple[ClientProxy, FitRes]] = []
        for cid, client in enumerate(clients):
            w, n, m = client.fit(global_w, {})
            fit_res = FitRes(
                status=Status(code=Code.OK, message=""),
                parameters=ndarrays_to_parameters(w),
                num_examples=n,
                metrics=m,
            )
            fit_results.append((_CID(str(cid)), fit_res))

        # ---- Policy divergence (before distillation) ----
        div = compute_policy_divergence(
            client_weights=[parameters_to_ndarrays(fr.parameters) for _, fr in fit_results],
            proxy_states=proxy_states,
            obs_dim=obs_dim, n_actions=n_actions, hidden=hidden,
            temperature=temperature,
        )

        # ---- Phase 2: aggregate via Flower FedDFStrategy ----
        agg_params, agg_metrics = strategy.aggregate_fit(
            server_round=rnd + 1, results=fit_results, failures=[]
        )
        if agg_params is not None:
            global_w = parameters_to_ndarrays(agg_params)
        distill_loss = agg_metrics.get("distill_loss", 0.0)
        client_returns = {
            operators[cid]["name"]: m.get("mean_return", 0.0)
            for cid, (_, fr) in enumerate(fit_results)
            for m in [fr.metrics]
        }

        # ---- Phase 3: evaluate global model (stress test) ----
        eval_ag = _make_agent(obs_dim, n_actions, algo, hp)
        eval_ag.set_weights(global_w)

        round_metrics: Dict[str, Dict] = {}
        for i, op in enumerate(operators):
            res = stress_evaluate(eval_ag, op, env_cfg,
                                  n_episodes=eval_episodes,
                                  seed_base=5_000_000 + rnd * 100 + i * 10)
            pe = res["per_event"]
            round_metrics[op["name"]] = {
                "mean_return":    res["mean_return"],
                "outage_rate":    res["outage_rate"],
                "sla_rate":       res["sla_rate"],
                "flood_outage":   pe.get("reg_flood", {}).get("outage_rate", 0.0),
                "context_outage": pe.get("context_surge", {}).get("outage_rate", 0.0),
                "per_event":      pe,
            }

        history.append({
            "round": rnd,
            "metrics": round_metrics,
            "distill_loss": distill_loss,
            "client_returns": client_returns,
            "policy_divergence": div["mean_kl"],
            "pairwise_kl": div["pairwise"],
        })

        if verbose:
            out = {n: round(m["outage_rate"], 3) for n, m in round_metrics.items()}
            fld = {n: round(m["flood_outage"], 3) for n, m in round_metrics.items()}
            print(f"  [FedDF r{rnd+1}/{rounds}]  outage={out}  flood={fld}")

    return {
        "history": history,
        "global_weights": global_w,
        "final_metrics": history[-1]["metrics"],
        "proxy_states": proxy_states,
    }
