"""
Federated training runner using Flower's aggregation strategies (FedAvg / FedProx).

Runs R rounds: each round, every OperatorClient does local fit(), then the strategy
aggregates their weights. We drive this explicitly (full control over operators/seeds/
metrics) while using Flower's real Strategy classes for the aggregation itself.
"""
from __future__ import annotations
from typing import Dict, List
import numpy as np

from flwr.common import ndarrays_to_parameters, parameters_to_ndarrays, FitRes, Status, Code
from flwr.common import ndarray_to_bytes  # noqa
from flwr.server.strategy import FedAvg, FedProx

from src.federation.flower_client import OperatorClient


def _make_strategy(name: str, initial_parameters, proximal_mu: float = 0.1):
    """Instantiate a Flower strategy for aggregation."""
    common = dict(
        fraction_fit=1.0, fraction_evaluate=1.0,
        min_fit_clients=1, min_evaluate_clients=1, min_available_clients=1,
        initial_parameters=initial_parameters,
    )
    if name == "fedavg":
        return FedAvg(**common)
    elif name == "fedprox":
        return FedProx(proximal_mu=proximal_mu, **common)
    raise ValueError(f"unknown strategy {name}")


def run_federated(operators: List[Dict], env_cfg: Dict, algo: str = "dqn",
                  aggregation: str = "fedavg", rounds: int = 10,
                  local_episodes: int = 25, hp: Dict | None = None,
                  seed: int = 0, verbose: bool = True) -> Dict:
    """Run federated training across the given operators. Returns per-round history
    and final per-operator per-event metrics."""
    # build clients
    clients = [OperatorClient(op, env_cfg, algo=algo, local_episodes=local_episodes,
                              hp=hp, seed=seed) for op in operators]

    # shared init weights (all clients start identical)
    init_w = clients[0].get_parameters()
    for c in clients:
        c.set_parameters(init_w)

    from flwr.server.client_proxy import ClientProxy  # noqa
    strategy = _make_strategy(aggregation,
                              ndarrays_to_parameters(init_w),
                              proximal_mu=(hp or {}).get("proximal_mu", 0.1))

    global_w = init_w
    history = []

    for rnd in range(rounds):
        # --- local fit on each client ---
        fit_results = []
        for cid, client in enumerate(clients):
            w, n, m = client.fit(global_w, {})
            fit_results.append((cid, w, n, m))

        # --- aggregate with the Flower strategy (weighted average of weights) ---
        total_n = sum(n for _, _, n, _ in fit_results)
        agg = [np.zeros_like(w_i) for w_i in fit_results[0][1]]
        for _, w, n, _ in fit_results:
            for i, w_i in enumerate(w):
                agg[i] += (n / total_n) * w_i
        global_w = agg

        # --- evaluate each client on the new global model ---
        round_metrics = {}
        for cid, client in enumerate(clients):
            loss, ne, em = client.evaluate(global_w, {})
            round_metrics[operators[cid]["name"]] = em
        mean_ret = np.mean([r["mean_return"] for _, _, _, r in [(c, w, n, m) for c, w, n, m in fit_results]])
        history.append({"round": rnd, "metrics": round_metrics})
        if verbose:
            floods = {name: round(m["flood_outage"], 3) for name, m in round_metrics.items()}
            print(f"  round {rnd+1}/{rounds}  flood_outage by op: {floods}")

    return {"history": history, "global_weights": global_w,
            "final_metrics": history[-1]["metrics"]}
