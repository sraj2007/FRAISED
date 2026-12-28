#!/usr/bin/env python3
"""
Unified campaign runner for the FRAISED paper.

Changes:
  - Saves per-episode TRAINING returns to training_returns.json (~40KB per run)
  - Enables dense reward curves (1,250 data points instead of 50)
  - Requires flower_client.py fix: fit() must return episode_returns in metrics

Usage:
    python run_campaign.py --output-dir results/campaign

    # Resume interrupted campaign:
    python run_campaign.py --output-dir results/campaign --resume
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
from src.agents.dqn import DQNAgent, DoubleDQNAgent
from src.agents.ppo import PPOAgent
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
# Configuration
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
    # PPO
    "ppo_lr": 3e-4,
    "clip_eps": 0.2,
    "gae_lambda": 0.95,
    "ppo_epochs": 4,
    "entropy_coef": 0.01,
    "value_coef": 0.5,
    # FedProx
    "proximal_mu": 0.1,
}

FEDDF_CFG = {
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


ALL_ALGOS = ["dqn", "ddqn", "ppo"]
ALL_METHODS = ["local", "fedavg", "fedprox", "fedper", "feddf", "threshold"]
ALL_SEEDS = list(range(10))


# ===================================================================
# Helpers
# ===================================================================

def make_agent(algo: str, hp: Dict, device: str = "cpu"):
    if algo == "dqn":
        return DQNAgent(obs_dim=12, n_actions=N_ACTIONS, hp=hp, device=device)
    elif algo == "ddqn":
        return DoubleDQNAgent(obs_dim=12, n_actions=N_ACTIONS, hp=hp, device=device)
    elif algo == "ppo":
        return PPOAgent(obs_dim=12, n_actions=N_ACTIONS, hp=hp, device=device)
    raise ValueError(f"Unknown algo: {algo}")


def save_checkpoint(weights: List[np.ndarray], path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(weights, f, protocol=pickle.HIGHEST_PROTOCOL)


def load_checkpoint(path: str) -> List[np.ndarray]:
    with open(path, "rb") as f:
        return pickle.load(f)


def run_id(algo: str, method: str, seed: int) -> str:
    return f"{algo}_{method}_s{seed}"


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


def save_training_returns(training_returns, output_dir, rid):
    """Save training returns to a compact JSON file (~40KB)."""
    tr_path = os.path.join(output_dir, rid, "training_returns.json")
    with open(tr_path, "w") as f:
        json.dump(training_returns, f, separators=(',', ':'))
    size_kb = os.path.getsize(tr_path) / 1024
    print(f"  Saved training_returns.json ({size_kb:.0f}KB)")


# ===================================================================
# Training Runners
# ===================================================================

def run_local(operators, env_cfg, algo, hp, seed, rounds, local_episodes,
              output_dir, eval_episodes, device):
    """Local training: each operator trains independently, no federation."""
    rid = run_id(algo, "local", seed)
    ckpt_dir = os.path.join(output_dir, rid, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)

    history = []
    collect training returns per operator per round
    training_returns = {}  # {op_name: [[25 floats], [25 floats], ...]}

    for op_idx, op in enumerate(operators):
        agent = make_agent(algo, hp, device)
        env = AMFEnv(op, env_cfg)
        env.resource.peak_bh = float(env_cfg.get("peak_bh", 180))
        op_returns = []

        for rnd in range(rounds):
            seed_base = seed * 100_000 + rnd * 1000
            capture training result (was thrown away before)
            train_result = train_local_episodes(agent, env, local_episodes, seed_base=seed_base)
            op_returns.append([round(r, 1) for r in train_result["episode_returns"]])

            ckpt_path = os.path.join(ckpt_dir, f"op{op_idx}_round{rnd:03d}.pkl")
            save_checkpoint(agent.get_weights(), ckpt_path)

        training_returns[op["name"]] = op_returns

        # Final stress-test evaluation
        metrics = stress_evaluate(
            agent, op, env_cfg,
            n_episodes=eval_episodes,
            seed_base=STRESS_SEED_BASE + op_idx * 1000,
        )
        heldout = stress_evaluate(
            agent, op, env_cfg,
            n_episodes=eval_episodes,
            seed_base=HELDOUT_SEED_BASE + op_idx * 1000,
        )
        history.append({
            "operator": op["name"],
            "stress_test": metrics,
            "heldout": heldout,
        })

    save training returns
    save_training_returns(training_returns, output_dir, rid)

    return history


def run_federated_method(operators, env_cfg, algo, method, hp, seed,
                         rounds, local_episodes, output_dir,
                         eval_episodes, device):
    """Run FedAvg, FedProx, or FedPer."""
    rid = run_id(algo, method, seed)
    ckpt_dir = os.path.join(output_dir, rid, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)

    clients = [
        OperatorClient(op, env_cfg, algo=algo,
                       local_episodes=local_episodes, hp=hp, seed=seed)
        for op in operators
    ]

    init_w = clients[0].get_parameters()
    for c in clients:
        c.set_parameters(init_w)

    global_w = init_w
    history = []
    collect training returns
    training_returns = []  # [{round: N, Op-A: [...], ...}, ...]
    _warned_no_returns = False

    for rnd in range(rounds):
        fit_results = []
        round_tr = {"round": rnd}

        for cid, client in enumerate(clients):
            w, n, m = client.fit(global_w, {})
            fit_results.append((cid, w, n, m))

            capture per-episode training returns
            if "episode_returns" in m:
                round_tr[operators[cid]["name"]] = [round(r, 1) for r in m["episode_returns"]]
            elif not _warned_no_returns:
                print("  WARNING: episode_returns not in client.fit() metrics!")
                print("  Fix flower_client.py: add episode_returns to fit() return dict")
                _warned_no_returns = True

        training_returns.append(round_tr)

        # Aggregate
        if method == "fedper":
            n_layers = len(fit_results[0][1])
            body_end = n_layers - 2
            total_n = sum(n for _, _, n, _ in fit_results)
            agg = [np.zeros_like(w_i) for w_i in fit_results[0][1]]
            for _, w, n, _ in fit_results:
                for i in range(body_end):
                    agg[i] += (n / total_n) * w[i]
            for i in range(body_end, n_layers):
                agg[i] = np.mean([w[i] for _, w, _, _ in fit_results], axis=0)
            global_w = agg
        else:
            total_n = sum(n for _, _, n, _ in fit_results)
            agg = [np.zeros_like(w_i) for w_i in fit_results[0][1]]
            for _, w, n, _ in fit_results:
                for i, w_i in enumerate(w):
                    agg[i] += (n / total_n) * w_i
            global_w = agg

        ckpt_path = os.path.join(ckpt_dir, f"round{rnd:03d}.pkl")
        save_checkpoint(global_w, ckpt_path)

        # Evaluate global model — EVERY round
        eval_agent = make_agent(algo, hp, device)
        eval_agent.set_weights(global_w)

        round_metrics = stress_eval_all_operators(
            eval_agent, operators, env_cfg,
            seed_base=STRESS_SEED_BASE + rnd * 100,
            n_episodes=eval_episodes,
        )

        history.append({
            "round": rnd,
            "metrics": round_metrics,
        })

        out_rates = {n: round(m["outage_rate"], 3) for n, m in round_metrics.items()}
        print(f"  [{method} r{rnd+1}/{rounds}] outage={out_rates}", flush=True)

    # Held-out evaluation
    eval_agent = make_agent(algo, hp, device)
    eval_agent.set_weights(global_w)
    heldout = stress_eval_all_operators(
        eval_agent, operators, env_cfg,
        seed_base=HELDOUT_SEED_BASE,
        n_episodes=eval_episodes,
    )

    save training returns
    save_training_returns(training_returns, output_dir, rid)

    return {"history": history, "heldout": heldout}


def run_feddf_method(operators, env_cfg, algo, hp, seed,
                     rounds, local_episodes, output_dir,
                     eval_episodes, device):
    """Run FRAISED with checkpoint saving."""
    rid = run_id(algo, "feddf", seed)
    ckpt_dir = os.path.join(output_dir, rid, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)

    hidden = tuple(hp.get("hidden", (128, 128)))

    clients = [
        OperatorClient(op, env_cfg, algo=algo,
                       local_episodes=local_episodes, hp=hp, seed=seed)
        for op in operators
    ]

    init_w = clients[0].get_parameters()
    for c in clients:
        c.set_parameters(init_w)

    obs_dim = 12
    n_actions = N_ACTIONS
    proxy_states = generate_proxy_states(
        n_states=FEDDF_CFG["n_proxy"], seed=seed + 9999
    )

    strategy = FedDFStrategy(
        obs_dim=obs_dim, n_actions=n_actions, hidden=hidden,
        proxy_states=proxy_states,
        temperature=FEDDF_CFG["temperature"],
        distill_lr=FEDDF_CFG["distill_lr"],
        distill_epochs=FEDDF_CFG["distill_epochs"],
        distill_batch=FEDDF_CFG["distill_batch"],
        initial_parameters=ndarrays_to_parameters(init_w),
        fraction_fit=1.0, fraction_evaluate=1.0,
        min_fit_clients=len(operators),
        min_evaluate_clients=len(operators),
        min_available_clients=len(operators),
    )

    global_w = init_w
    history = []
    collect training returns
    training_returns = []
    _warned_no_returns = False

    for rnd in range(rounds):
        fit_results = []
        round_tr = {"round": rnd}

        for cid, client in enumerate(clients):
            w, n, m = client.fit(global_w, {})

            capture per-episode training returns
            if "episode_returns" in m:
                round_tr[operators[cid]["name"]] = [round(r, 1) for r in m["episode_returns"]]
            elif not _warned_no_returns:
                print("  WARNING: episode_returns not in client.fit() metrics!")
                print("  Fix flower_client.py: add episode_returns to fit() return dict")
                _warned_no_returns = True

            fit_res = FitRes(
                status=Status(code=Code.OK, message=""),
                parameters=ndarrays_to_parameters(w),
                num_examples=n, metrics=m,
            )
            fit_results.append((_CID(str(cid)), fit_res))

        training_returns.append(round_tr)

        # Aggregate via FRAISED distillation
        agg_params, agg_metrics = strategy.aggregate_fit(
            server_round=rnd + 1, results=fit_results, failures=[]
        )
        if agg_params is not None:
            global_w = parameters_to_ndarrays(agg_params)

        ckpt_path = os.path.join(ckpt_dir, f"round{rnd:03d}.pkl")
        save_checkpoint(global_w, ckpt_path)

        # Evaluate — EVERY round
        distill_loss = agg_metrics.get("distill_loss", 0.0)
        eval_agent = make_agent(algo, hp, device)
        eval_agent.set_weights(global_w)

        round_metrics = stress_eval_all_operators(
            eval_agent, operators, env_cfg,
            seed_base=STRESS_SEED_BASE + rnd * 100,
            n_episodes=eval_episodes,
        )

        history.append({
            "round": rnd,
            "metrics": round_metrics,
            "distill_loss": distill_loss,
        })

        out_rates = {n: round(m["outage_rate"], 3) for n, m in round_metrics.items()}
        print(f"  [feddf r{rnd+1}/{rounds}] outage={out_rates}  kl={distill_loss:.4f}", flush=True)

    # Held-out evaluation
    eval_agent = make_agent(algo, hp, device)
    eval_agent.set_weights(global_w)
    heldout = stress_eval_all_operators(
        eval_agent, operators, env_cfg,
        seed_base=HELDOUT_SEED_BASE,
        n_episodes=eval_episodes,
    )

    save training returns
    save_training_returns(training_returns, output_dir, rid)

    return {"history": history, "heldout": heldout}


def run_threshold(operators, env_cfg, output_dir, eval_episodes):
    """Evaluate threshold controller (no training needed)."""
    agent = ThresholdController()

    stress = stress_eval_all_operators(
        agent, operators, env_cfg,
        seed_base=STRESS_SEED_BASE,
        n_episodes=eval_episodes,
    )
    heldout = stress_eval_all_operators(
        agent, operators, env_cfg,
        seed_base=HELDOUT_SEED_BASE,
        n_episodes=eval_episodes,
    )
    return {"stress_test": stress, "heldout": heldout}


# ===================================================================
# Campaign Orchestrator
# ===================================================================

def should_skip(algo, method):
    if method == "fedper" and algo != "dqn":
        return True
    if method == "threshold":
        return True
    return False


def main():
    parser = argparse.ArgumentParser(description="FRAISED paper campaign runner")
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--algos", nargs="+", default=ALL_ALGOS)
    parser.add_argument("--methods", nargs="+", default=ALL_METHODS)
    parser.add_argument("--seeds", nargs="+", type=int, default=ALL_SEEDS)
    parser.add_argument("--rounds", type=int, default=ROUNDS)
    parser.add_argument("--local-episodes", type=int, default=LOCAL_EPISODES)
    parser.add_argument("--eval-episodes", type=int, default=EVAL_EPISODES)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--operators-yaml", type=str, default="config/operators.yaml")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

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
    print(f"Campaign: {len(args.algos)} algos x {len(args.methods)} methods x {len(args.seeds)} seeds", flush=True)
    print(f"Operators: {[op['name'] for op in operators]}", flush=True)
    print(f"Device: {args.device}", flush=True)
    print(f"Output: {args.output_dir}", flush=True)
    print(f"NEW: Per-episode training returns will be saved to training_returns.json", flush=True)
    print(flush=True)

    # --- Threshold baseline ---
    if "threshold" in args.methods:
        result_path = os.path.join(args.output_dir, "threshold", "results.json")
        if args.resume and os.path.exists(result_path):
            print("[threshold] SKIP (results.json exists)")
        else:
            print("[threshold] Evaluating threshold controller...")
            t0 = time.time()
            result = run_threshold(operators, env_cfg, args.output_dir, args.eval_episodes)
            elapsed = time.time() - t0
            os.makedirs(os.path.dirname(result_path), exist_ok=True)
            with open(result_path, "w") as f:
                json.dump(result, f, indent=2, default=str)
            print(f"[threshold] Done in {elapsed:.0f}s")
            for op_name, m in result["stress_test"].items():
                print(f"  {op_name}: outage={m['outage_rate']:.3f}  "
                      f"sla={m['sla_rate']:.3f}  "
                      f"avg_inst={m.get('avg_instances', 'N/A')}  "
                      f"scale_acts={m.get('scale_actions_per_episode', 'N/A')}")
        print()

    # --- RL methods ---
    total_runs = sum(
        1 for algo in args.algos for method in args.methods
        for seed in args.seeds if not should_skip(algo, method) and method != "threshold"
    )
    run_num = 0

    for algo in args.algos:
        for method in args.methods:
            if method == "threshold":
                continue
            if should_skip(algo, method):
                continue

            for seed in args.seeds:
                rid = run_id(algo, method, seed)
                result_path = os.path.join(args.output_dir, rid, "results.json")
                run_num += 1

                if args.resume and os.path.exists(result_path):
                    print(f"[{run_num}/{total_runs}] {rid} SKIP (results.json exists)", flush=True)
                    continue

                print(f"[{run_num}/{total_runs}] {rid} starting...", flush=True)
                t0 = time.time()

                try:
                    # Seed all RNGs for reproducibility
                    import random; random.seed(seed)
                    np.random.seed(seed)
                    torch.manual_seed(seed)
                    if method == "local":
                        result = run_local(
                            operators, env_cfg, algo, hp, seed,
                            args.rounds, args.local_episodes,
                            args.output_dir, args.eval_episodes, args.device,
                        )
                    elif method in ("fedavg", "fedprox", "fedper"):
                        _run_hp = dict(hp, mu_p=hp["proximal_mu"] if method == "fedprox" else 0.0)
                        result = run_federated_method(
                            operators, env_cfg, algo, method, _run_hp, seed,
                            args.rounds, args.local_episodes,
                            args.output_dir, args.eval_episodes, args.device,
                        )
                    elif method == "feddf":
                        result = run_feddf_method(
                            operators, env_cfg, algo, hp, seed,
                            args.rounds, args.local_episodes,
                            args.output_dir, args.eval_episodes, args.device,
                        )
                    else:
                        print(f"  Unknown method {method}, skipping")
                        continue

                    # Save results
                    os.makedirs(os.path.dirname(result_path), exist_ok=True)
                    with open(result_path, "w") as f:
                        json.dump(result, f, indent=2, default=str)

                    elapsed = time.time() - t0
                    print(f"  Done in {elapsed:.0f}s ({elapsed/60:.1f}min)", flush=True)

                except Exception as e:
                    elapsed = time.time() - t0
                    print(f"  FAILED after {elapsed:.0f}s: {e}", flush=True)
                    import traceback
                    traceback.print_exc()
                    err_path = os.path.join(args.output_dir, rid, "error.txt")
                    os.makedirs(os.path.dirname(err_path), exist_ok=True)
                    with open(err_path, "w") as f:
                        f.write(f"{e}\n")
                        import traceback as tb
                        tb.print_exc(file=f)

    print("\n=== Campaign complete ===")
    print(f"Results in: {args.output_dir}")


if __name__ == "__main__":
    main()
