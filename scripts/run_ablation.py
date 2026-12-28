#!/usr/bin/env python3
"""
Ablation campaign for FRAISED (DQN only, 10 seeds per condition).
Runs 9 ablation conditions to fill Table 16 and Figure 8.

Conditions (from Table 16):
  Structural:
    1. no_distill      – FedAvg aggregation (no distillation step)
    2. single_teacher   – 1-client teacher instead of full 5-client ensemble
    3. random_proxy     – random proxy states instead of generate_proxy_states()
  Temperature:
    4. tau_0.5          – τ = 0.5
    5. tau_1.0          – τ = 1.0
    6. tau_5.0          – τ = 5.0
  Proxy size:
    7. n_100            – 100 proxy states
    8. n_250            – 250 proxy states
    9. n_1000           – 1,000 proxy states

Default (baseline already in campaign): τ = 2.0, n = 500, full ensemble.

Usage:
    # Full ablation (90 runs: 9 conditions × 10 seeds):
    python run_ablation.py --output-dir results/ablation

    # Resume interrupted run:
    python run_ablation.py --output-dir results/ablation --resume

    # Test a single condition (e.g., just tau_0.5, seed 0):
    python run_ablation.py --output-dir results/ablation --conditions tau_0.5 --seeds 0

Estimated time: ~15-20 hours on RTX 2060 (each run ~10 min × 90 runs)
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch

# Ensure src is importable
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.env.amf_env import AMFEnv, N_ACTIONS
from src.env.config_loader import load_operators
from src.agents.dqn import DQNAgent
from src.agents.threshold import ThresholdController
from src.federation.flower_client import OperatorClient
from src.federation.feddf import (
    FedDFStrategy, generate_proxy_states, server_distill,
    compute_policy_divergence, _CID,
)
from src.federation.train_loop import train_local_episodes, evaluate
from src.eval.stress_test import stress_evaluate, STRESS_EVENT_RATES

from flwr.common import (
    ndarrays_to_parameters, parameters_to_ndarrays,
    FitRes, Status, Code,
)

# ===================================================================
# Configuration (same as campaign)
# ===================================================================
DEFAULT_ENV_CFG = {
    "n_steps": 96,
    "peak_bh": 180,
}

DEFAULT_HP = {
    "hidden": (128, 128),
    "gamma": 0.99,
    "lr": 1e-3,
    "batch": 64,
    "eps_start": 1.0,
    "eps_end": 0.05,
    "eps_decay": 0.995,
    "target_update": 200,
    "warmup": 500,
    "buffer": 50_000,
}

# Default FRAISED config (baseline)
FEDDF_BASELINE = {
    "n_proxy": 500,
    "temperature": 2.0,
    "distill_lr": 1e-3,
    "distill_epochs": 50,
    "distill_batch": 128,
}

ROUNDS = 50
LOCAL_EPISODES = 25
EVAL_EPISODES = 50
STRESS_SEED_BASE = 4_000_000
HELDOUT_SEED_BASE = 6_000_000

OPERATORS_YAML = "config/operators.yaml"


# ===================================================================
# Ablation Conditions
# ===================================================================
ABLATION_CONDITIONS = {
    # --- Structural ---
    "no_distill": {
        "desc": "No distillation (FedAvg aggregation)",
        "mode": "no_distill",
        "feddf": FEDDF_BASELINE,
    },
    "single_teacher": {
        "desc": "Single-client teacher (1 of 5)",
        "mode": "single_teacher",
        "feddf": FEDDF_BASELINE,
    },
    "random_proxy": {
        "desc": "Random proxy states (uniform noise)",
        "mode": "random_proxy",
        "feddf": FEDDF_BASELINE,
    },
    # --- Temperature ---
    "tau_0.5": {
        "desc": "Temperature τ = 0.5",
        "mode": "standard",
        "feddf": {**FEDDF_BASELINE, "temperature": 0.5},
    },
    "tau_1.0": {
        "desc": "Temperature τ = 1.0",
        "mode": "standard",
        "feddf": {**FEDDF_BASELINE, "temperature": 1.0},
    },
    "tau_5.0": {
        "desc": "Temperature τ = 5.0",
        "mode": "standard",
        "feddf": {**FEDDF_BASELINE, "temperature": 5.0},
    },
    # --- Proxy size ---
    "n_100": {
        "desc": "Proxy set size n = 100",
        "mode": "standard",
        "feddf": {**FEDDF_BASELINE, "n_proxy": 100},
    },
    "n_250": {
        "desc": "Proxy set size n = 250",
        "mode": "standard",
        "feddf": {**FEDDF_BASELINE, "n_proxy": 250},
    },
    "n_1000": {
        "desc": "Proxy set size n = 1,000",
        "mode": "standard",
        "feddf": {**FEDDF_BASELINE, "n_proxy": 1000},
    },
}


# ===================================================================
# Helpers
# ===================================================================

def make_agent(hp: Dict, device: str = "cpu"):
    """Create a DQN agent (ablation is DQN-only)."""
    return DQNAgent(obs_dim=12, n_actions=N_ACTIONS, hp=hp, device=device)


def save_checkpoint(weights: List[np.ndarray], path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(weights, f, protocol=pickle.HIGHEST_PROTOCOL)


def stress_eval_all_operators(agent, operators, env_cfg, seed_base, n_episodes):
    results = {}
    for i, op in enumerate(operators):
        res = stress_evaluate(
            agent, op, env_cfg,
            n_episodes=n_episodes,
            seed_base=seed_base + i * 1000,
        )
        results[op["name"]] = res
    return results


def fedavg_aggregate(fit_results):
    """Simple FedAvg: weighted average of client parameters.
    fit_results is a list of (_CID, FitRes) tuples."""
    # Extract weights and example counts from FitRes objects
    all_weights = []
    all_counts = []
    for _cid, fit_res in fit_results:
        w = parameters_to_ndarrays(fit_res.parameters)
        all_weights.append(w)
        all_counts.append(fit_res.num_examples)

    # Weighted average
    total = sum(all_counts)
    if total == 0:
        total = len(all_counts)  # fallback: equal weight
    avg_weights = []
    for layer_idx in range(len(all_weights[0])):
        layer_avg = sum(
            w[layer_idx] * (n / total)
            for w, n in zip(all_weights, all_counts)
        )
        avg_weights.append(layer_avg)

    return avg_weights


# ===================================================================
# Ablation Runner
# ===================================================================

def run_ablation_condition(
    condition_name: str,
    condition_cfg: dict,
    operators,
    env_cfg,
    hp,
    seed: int,
    output_dir: str,
    device: str,
):
    """Run one ablation condition for one seed."""
    mode = condition_cfg["mode"]
    feddf_cfg = condition_cfg["feddf"]
    algo = "dqn"

    rid = f"ablation_{condition_name}_s{seed}"
    ckpt_dir = os.path.join(output_dir, rid, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)

    hidden = tuple(hp.get("hidden", (128, 128)))
    obs_dim = 12
    n_actions = N_ACTIONS

    # Create clients
    clients = [
        OperatorClient(op, env_cfg, algo=algo,
                       local_episodes=LOCAL_EPISODES, hp=hp, seed=seed)
        for op in operators
    ]

    init_w = clients[0].get_parameters()
    for c in clients:
        c.set_parameters(init_w)

    # --- Proxy states ---
    if mode == "random_proxy":
        # Random proxy states: uniform noise in [0, 1] range
        rng = np.random.RandomState(seed + 9999)
        proxy_states = torch.tensor(
            rng.uniform(0, 1, size=(feddf_cfg["n_proxy"], obs_dim)),
            dtype=torch.float32,
        )
    else:
        proxy_states = generate_proxy_states(
            n_states=feddf_cfg["n_proxy"], seed=seed + 9999
        )

    # --- Strategy ---
    # For no_distill mode, we still create a strategy but won't use it
    if mode != "no_distill":
        strategy = FedDFStrategy(
            obs_dim=obs_dim, n_actions=n_actions, hidden=hidden,
            proxy_states=proxy_states,
            temperature=feddf_cfg["temperature"],
            distill_lr=feddf_cfg["distill_lr"],
            distill_epochs=feddf_cfg["distill_epochs"],
            distill_batch=feddf_cfg["distill_batch"],
            initial_parameters=ndarrays_to_parameters(init_w),
            fraction_fit=1.0, fraction_evaluate=1.0,
            min_fit_clients=len(operators),
            min_evaluate_clients=len(operators),
            min_available_clients=len(operators),
        )

    global_w = init_w
    history = []

    for rnd in range(ROUNDS):
        # Local training
        fit_results = []
        for cid, client in enumerate(clients):
            w, n, m = client.fit(global_w, {})
            fit_res = FitRes(
                status=Status(code=Code.OK, message=""),
                parameters=ndarrays_to_parameters(w),
                num_examples=n, metrics=m,
            )
            fit_results.append((_CID(str(cid)), fit_res))

        # --- Aggregation (varies by ablation mode) ---
        distill_loss = 0.0

        if mode == "no_distill":
            # Simple FedAvg: weighted average, no distillation
            global_w = fedavg_aggregate(fit_results)

        elif mode == "single_teacher":
            # Pick 1 random client as the sole "teacher"
            rng = np.random.RandomState(seed * 1000 + rnd)
            teacher_idx = rng.randint(0, len(operators))
            single_result = [fit_results[teacher_idx]]
            # Feed only 1 client to the strategy
            agg_params, agg_metrics = strategy.aggregate_fit(
                server_round=rnd + 1, results=single_result, failures=[]
            )
            if agg_params is not None:
                global_w = parameters_to_ndarrays(agg_params)
            distill_loss = agg_metrics.get("distill_loss", 0.0)

        else:
            # Standard FRAISED with modified config (temperature, proxy size, random proxy)
            agg_params, agg_metrics = strategy.aggregate_fit(
                server_round=rnd + 1, results=fit_results, failures=[]
            )
            if agg_params is not None:
                global_w = parameters_to_ndarrays(agg_params)
            distill_loss = agg_metrics.get("distill_loss", 0.0)

        # Save checkpoint
        ckpt_path = os.path.join(ckpt_dir, f"round{rnd:03d}.pkl")
        save_checkpoint(global_w, ckpt_path)

        # Evaluate every round
        eval_agent = make_agent(hp, device)
        eval_agent.set_weights(global_w)

        round_metrics = stress_eval_all_operators(
            eval_agent, operators, env_cfg,
            seed_base=STRESS_SEED_BASE + rnd * 100,
            n_episodes=EVAL_EPISODES,
        )

        history.append({
            "round": rnd,
            "metrics": round_metrics,
            "distill_loss": distill_loss,
        })

        out_rates = {n: round(m["outage_rate"], 3) for n, m in round_metrics.items()}
        print(f"  [r{rnd+1}/{ROUNDS}] outage={out_rates}  kl={distill_loss:.4f}", flush=True)

    # Held-out evaluation
    eval_agent = make_agent(hp, device)
    eval_agent.set_weights(global_w)
    heldout = stress_eval_all_operators(
        eval_agent, operators, env_cfg,
        seed_base=HELDOUT_SEED_BASE,
        n_episodes=EVAL_EPISODES,
    )

    return {"history": history, "heldout": heldout}


# ===================================================================
# Main
# ===================================================================

def main():
    parser = argparse.ArgumentParser(description="FRAISED ablation campaign (DQN, 10 seeds)")
    parser.add_argument("--output-dir", type=str, default="results/ablation")
    parser.add_argument("--conditions", nargs="+",
                        default=list(ABLATION_CONDITIONS.keys()),
                        help="Which conditions to run (default: all 9)")
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(10)),
                        help="Random seeds (default: 0-9)")
    parser.add_argument("--device", type=str,
                        default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--resume", action="store_true",
                        help="Skip runs that already have results.json")
    parser.add_argument("--operators-yaml", type=str, default=OPERATORS_YAML)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # Load operators
    try:
        operators, env_cfg_loaded = load_operators(args.operators_yaml)
        env_cfg = {**DEFAULT_ENV_CFG, **env_cfg_loaded}
    except Exception:
        import yaml
        with open(args.operators_yaml) as f:
            cfg = yaml.safe_load(f)
        operators = cfg["operators"]
        env_cfg = {**DEFAULT_ENV_CFG, **cfg.get("env", {})}

    hp = dict(DEFAULT_HP)

    # Validate conditions
    for cond in args.conditions:
        if cond not in ABLATION_CONDITIONS:
            print(f"ERROR: Unknown condition '{cond}'")
            print(f"Available: {list(ABLATION_CONDITIONS.keys())}")
            sys.exit(1)

    total_runs = len(args.conditions) * len(args.seeds)
    print("=" * 60)
    print(f"ABLATION CAMPAIGN: {len(args.conditions)} conditions × {len(args.seeds)} seeds = {total_runs} runs")
    print(f"Algorithm: DQN only")
    print(f"Device: {args.device}")
    print(f"Output: {args.output_dir}")
    print("=" * 60)
    print()

    for cond_name in args.conditions:
        cfg = ABLATION_CONDITIONS[cond_name]
        print(f"--- Condition: {cond_name} ({cfg['desc']}) ---")
        print(f"    Mode: {cfg['mode']}, τ={cfg['feddf']['temperature']}, n={cfg['feddf']['n_proxy']}")
        print()

    run_num = 0
    failed = []

    for cond_name in args.conditions:
        cfg = ABLATION_CONDITIONS[cond_name]
        for seed in args.seeds:
            rid = f"ablation_{cond_name}_s{seed}"
            result_path = os.path.join(args.output_dir, rid, "results.json")
            run_num += 1

            if args.resume and os.path.exists(result_path):
                print(f"[{run_num}/{total_runs}] {rid} SKIP (results.json exists)", flush=True)
                continue

            print(f"\n[{run_num}/{total_runs}] {rid} — {cfg['desc']}", flush=True)
            t0 = time.time()

            try:
                result = run_ablation_condition(
                    cond_name, cfg, operators, env_cfg, hp,
                    seed, args.output_dir, args.device,
                )

                os.makedirs(os.path.dirname(result_path), exist_ok=True)
                with open(result_path, "w") as f:
                    json.dump(result, f, indent=2, default=str)

                elapsed = time.time() - t0
                # Print final outage
                ho_rates = {op: round(m["outage_rate"], 3) for op, m in result["heldout"].items()}
                mean_outage = np.mean(list(m["outage_rate"] for m in result["heldout"].values()))
                print(f"  Done in {elapsed:.0f}s ({elapsed/60:.1f}min). "
                      f"Mean outage: {mean_outage:.3f}  Detail: {ho_rates}", flush=True)

            except Exception as e:
                elapsed = time.time() - t0
                print(f"  FAILED after {elapsed:.0f}s: {e}", flush=True)
                import traceback
                traceback.print_exc()
                failed.append(rid)
                # Save error
                err_path = os.path.join(args.output_dir, rid, "error.txt")
                os.makedirs(os.path.dirname(err_path), exist_ok=True)
                with open(err_path, "w") as f:
                    f.write(f"{e}\n")
                    traceback.print_exc(file=f)

    print("\n" + "=" * 60)
    print("ABLATION CAMPAIGN COMPLETE")
    if failed:
        print(f"  FAILED: {len(failed)} runs: {failed}")
        print("  Rerun with --resume to retry failed runs after fixing issues.")
    else:
        print(f"  All {total_runs} runs completed successfully.")
    print(f"  Results in: {args.output_dir}")
    print("=" * 60)


if __name__ == "__main__":
    main()
