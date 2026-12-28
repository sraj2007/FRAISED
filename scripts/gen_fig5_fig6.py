#!/usr/bin/env python3
"""
Generate Figure 5 (federation effect bar chart) and Figure 6 (per-event
outage bar chart) directly from campaign results.json files.
Also prints updated Table 10-15 numbers for the .tex files.

Run from WSL:
    python gen_fig5_fig6.py

Output:
    ~/frl-amf-paper/figures/figure_5_federation_effect.pdf
    ~/frl-amf-paper/figures/figure_6_per_event_outage.pdf
    ~/frl-amf-paper/figures/updated_table_numbers.txt
"""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import rcParams

# ── Paths ──
RESULTS_DIR = os.path.expanduser("results/campaign")
OUT_DIR = os.path.expanduser("~/frl-amf-paper/figures")
os.makedirs(OUT_DIR, exist_ok=True)

OPERATORS = ['Op-A', 'Op-B', 'Op-C', 'Op-D', 'Op-E']
SEEDS = list(range(10))

# ── IEEE-style formatting ──
rcParams.update({
    'font.family': 'Liberation Sans',
    'font.serif': ['Times New Roman', 'Times', 'DejaVu Serif'],
    'font.size': 9,
    'axes.labelsize': 10,
    'axes.titlesize': 10,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'legend.fontsize': 8,
    'figure.dpi': 300,
})

# ── Load data ──
def load_operator_data(algo, method, seed, metric_path='outage_rate'):
    """Return dict {operator: value} for one run."""
    dirname = f"{algo}_{method}_s{seed}" if method != 'local' else f"{algo}_local_s{seed}"
    rpath = os.path.join(RESULTS_DIR, dirname, 'results.json')
    if not os.path.exists(rpath):
        return None
    with open(rpath) as f:
        data = json.load(f)

    result = {}
    if isinstance(data, list):
        # Local run: list of 5 operator dicts → use stress_test
        for item in data:
            op = item['operator']
            if metric_path == 'outage_rate':
                result[op] = item['stress_test']['outage_rate']
            elif metric_path.startswith('per_event.'):
                parts = metric_path.split('.')
                event, field = parts[1], parts[2]
                result[op] = item['stress_test']['per_event'].get(event, {}).get(field, np.nan)
    elif isinstance(data, dict) and 'heldout' in data:
        # Federated run: dict with heldout → use heldout
        for op in OPERATORS:
            if op in data['heldout']:
                if metric_path == 'outage_rate':
                    result[op] = data['heldout'][op]['outage_rate']
                elif metric_path.startswith('per_event.'):
                    parts = metric_path.split('.')
                    event, field = parts[1], parts[2]
                    result[op] = data['heldout'][op]['per_event'].get(event, {}).get(field, np.nan)
    return result


def compute_means(algo, method, metric_path='outage_rate'):
    """Return (means_dict, stds_dict) across seeds for each operator."""
    per_op = {op: [] for op in OPERATORS}
    for seed in SEEDS:
        d = load_operator_data(algo, method, seed, metric_path)
        if d is None:
            continue
        for op in OPERATORS:
            if op in d:
                per_op[op].append(d[op])
    means = {}
    stds = {}
    for op in OPERATORS:
        if per_op[op]:
            means[op] = np.mean(per_op[op])
            stds[op] = np.std(per_op[op])
        else:
            means[op] = np.nan
            stds[op] = np.nan
    n_seeds = len(per_op[OPERATORS[0]]) if per_op[OPERATORS[0]] else 0
    return means, stds, n_seeds


def compute_global_mean(algo, method, metric_path='outage_rate'):
    """Return global mean across all operators and seeds."""
    means, _, _ = compute_means(algo, method, metric_path)
    vals = [v for v in means.values() if not np.isnan(v)]
    return np.mean(vals) if vals else np.nan


# ══════════════════════════════════════════════════════════════
# FIGURE 5: Federation Effect — Outage Change vs Local (DQN)
# ══════════════════════════════════════════════════════════════
def gen_figure_5():
    algo = 'dqn'
    methods_fed = ['fedavg', 'fedprox', 'fedper', 'feddf']
    labels = {
        'fedavg': 'FedAvg', 'fedprox': 'FedProx',
        'fedper': 'FedPer', 'feddf': 'FRAISED',
    }
    colors = {
        'fedavg': '#E74C3C', 'fedprox': '#F39C12',
        'fedper': '#3498DB', 'feddf': '#27AE60',
    }

    local_means, _, _ = compute_means(algo, 'local')

    fig, ax = plt.subplots(figsize=(3.5, 2.8))
    x = np.arange(len(OPERATORS))
    width = 0.18
    offsets = np.arange(len(methods_fed)) - (len(methods_fed) - 1) / 2

    for i, method in enumerate(methods_fed):
        m_means, _, _ = compute_means(algo, method)
        reductions = [local_means[op] - m_means[op] for op in OPERATORS]
        ax.bar(x + offsets[i] * width, reductions, width * 0.9,
               label=labels[method], color=colors[method],
               edgecolor='white', linewidth=0.3)

    ax.axhline(y=0, color='black', linewidth=0.5)
    ax.set_xlabel('Operator')
    ax.set_ylabel('Outage Reduction (positive = federation helps)')
    ax.set_xticks(x)
    ax.set_xticklabels(OPERATORS)
    ax.legend(loc='upper right', ncol=2, framealpha=0.9, fontsize=7)
    ax.grid(axis='y', alpha=0.3, linewidth=0.5)
    ax.set_axisbelow(True)

    plt.tight_layout()
    outpath = os.path.join(OUT_DIR, "figure_5_federation_effect.pdf")
    fig.savefig(outpath, format='pdf', bbox_inches='tight')
    plt.close()
    print(f"[OK] Saved {outpath}")


# ══════════════════════════════════════════════════════════════
# FIGURE 6: Per-Event Outage Rates (DQN, 10 seeds)
# ══════════════════════════════════════════════════════════════
def gen_figure_6():
    algo = 'dqn'
    methods = ['local', 'fedavg', 'feddf']
    labels = {'local': 'Local', 'fedavg': 'FedAvg', 'feddf': 'FRAISED'}
    colors = {'local': '#808080', 'fedavg': '#E74C3C', 'feddf': '#27AE60'}

    events = [
        ('reg_flood', 'Registration Flood (CPU-bound)', 'Flood Outage Rate'),
        ('context_surge', 'Context Surge (MEM-bound)', 'Context Outage Rate'),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8))

    for panel_idx, (event_key, event_title, ylabel) in enumerate(events):
        ax = axes[panel_idx]
        x = np.arange(len(OPERATORS))
        width = 0.25
        offsets = np.arange(len(methods)) - (len(methods) - 1) / 2

        for i, method in enumerate(methods):
            metric = f"per_event.{event_key}.outage_rate"
            m_means, m_stds, _ = compute_means(algo, method, metric)
            vals = [m_means[op] for op in OPERATORS]
            errs = [m_stds[op] for op in OPERATORS]
            ax.bar(x + offsets[i] * width, vals, width * 0.9,
                   yerr=errs, capsize=2,
                   label=labels[method], color=colors[method],
                   edgecolor='white', linewidth=0.3,
                   error_kw={'linewidth': 0.5})

        ax.set_title(event_title, fontsize=9, fontweight='bold')
        ax.set_xlabel('Operator')
        ax.set_ylabel(ylabel)
        ax.set_xticks(x)
        ax.set_xticklabels(OPERATORS)
        ax.set_ylim(0, 0.8)
        ax.grid(axis='y', alpha=0.3, linewidth=0.5)
        ax.set_axisbelow(True)
        if panel_idx == 0:
            ax.legend(loc='upper right', fontsize=7, framealpha=0.9)

    plt.tight_layout()
    outpath = os.path.join(OUT_DIR, "figure_6_per_event_outage.pdf")
    fig.savefig(outpath, format='pdf', bbox_inches='tight')
    plt.close()
    print(f"[OK] Saved {outpath}")


# ══════════════════════════════════════════════════════════════
# TABLE NUMBER GENERATOR — prints all updated values for .tex
# ══════════════════════════════════════════════════════════════
def gen_table_numbers():
    """Print all table numbers from campaign for updating .tex files."""
    lines = []
    lines.append("=" * 70)
    lines.append("UPDATED TABLE NUMBERS FROM campaign (10 seeds)")
    lines.append("Copy these into your .tex files to replace old values")
    lines.append("=" * 70)

    algos = ['dqn', 'ddqn', 'ppo']
    algo_labels = {'dqn': 'DQN', 'ddqn': 'DDQN', 'ppo': 'PPO'}
    methods = ['local', 'fedavg', 'fedprox', 'fedper', 'feddf']
    method_labels = {
        'local': 'Local', 'fedavg': 'FedAvg', 'fedprox': 'FedProx',
        'fedper': 'FedPer', 'feddf': 'FRAISED',
    }

    # ── Tables 10-12: Overall outage rate ──
    table_map = {'dqn': 10, 'ddqn': 11, 'ppo': 12}
    for algo in algos:
        tnum = table_map[algo]
        lines.append(f"\n{'─' * 70}")
        lines.append(f"TABLE {tnum}: {algo_labels[algo]} Overall Outage Rate (mean ± std)")
        lines.append(f"{'─' * 70}")
        lines.append(f"{'Method':12s} {'Op-A':>12s} {'Op-B':>12s} {'Op-C':>12s} {'Op-D':>12s} {'Op-E':>12s}  {'Mean':>8s}  Seeds")

        for method in methods:
            # FedPer only exists for DQN
            if method == 'fedper' and algo != 'dqn':
                continue
            m, s, n = compute_means(algo, method)
            if n == 0:
                lines.append(f"  {method_labels[method]:10s}  (no data)")
                continue
            parts = []
            vals = []
            for op in OPERATORS:
                if np.isnan(m[op]):
                    parts.append(f"{'---':>12s}")
                else:
                    parts.append(f"{m[op]:.3f}±{s[op]:.3f}")
                    vals.append(m[op])
            gmean = np.mean(vals) if vals else np.nan
            lines.append(f"  {method_labels[method]:10s} {' '.join(parts)}  {gmean:.4f}  n={n}")

    # ── Table 13: Federation improvement (%) vs Local ──
    lines.append(f"\n{'─' * 70}")
    lines.append("TABLE 13: Relative Improvement vs Local (%)")
    lines.append(f"{'─' * 70}")
    for algo in algos:
        lines.append(f"\n  {algo_labels[algo]}:")
        local_m, _, _ = compute_means(algo, 'local')
        local_global = np.mean([local_m[op] for op in OPERATORS if not np.isnan(local_m[op])])

        for method in ['fedavg', 'fedprox', 'fedper', 'feddf']:
            if method == 'fedper' and algo != 'dqn':
                continue
            fed_m, _, n = compute_means(algo, method)
            if n == 0:
                continue
            fed_global = np.mean([fed_m[op] for op in OPERATORS if not np.isnan(fed_m[op])])
            pct = (fed_global - local_global) / local_global * 100
            lines.append(f"    {method_labels[method]:10s}: global_mean={fed_global:.4f}  vs_local={pct:+.1f}%")

    # ── Table 14: Per-event outage rates (DQN) ──
    events = ['none', 'reg_flood', 'latency_surge', 'handover_storm', 'context_surge', 'instance_fail']
    event_labels = {
        'none': 'None', 'reg_flood': 'Flood', 'latency_surge': 'Latency',
        'handover_storm': 'Handover', 'context_surge': 'Context', 'instance_fail': 'InstFail',
    }
    lines.append(f"\n{'─' * 70}")
    lines.append("TABLE 14: DQN Per-Event Outage Rates")
    lines.append(f"{'─' * 70}")
    for event in events:
        lines.append(f"\n  Event: {event_labels[event]}")
        lines.append(f"  {'Method':12s} {'Op-A':>12s} {'Op-B':>12s} {'Op-C':>12s} {'Op-D':>12s} {'Op-E':>12s}")
        for method in ['local', 'fedavg', 'fedprox', 'fedper', 'feddf']:
            metric = f"per_event.{event}.outage_rate"
            m, s, n = compute_means('dqn', method, metric)
            if n == 0:
                continue
            parts = []
            for op in OPERATORS:
                if np.isnan(m[op]):
                    parts.append(f"{'---':>12s}")
                else:
                    parts.append(f"{m[op]:.3f}±{s[op]:.3f}")
            lines.append(f"  {method_labels[method]:10s} {' '.join(parts)}")

    # ── Table 15: PPO Per-Event (check if identical issue persists) ──
    lines.append(f"\n{'─' * 70}")
    lines.append("TABLE 15: PPO Per-Event Outage Rates")
    lines.append(f"{'─' * 70}")
    for event in events:
        lines.append(f"\n  Event: {event_labels[event]}")
        lines.append(f"  {'Method':12s} {'Op-A':>12s} {'Op-B':>12s} {'Op-C':>12s} {'Op-D':>12s} {'Op-E':>12s}")
        for method in ['local', 'fedavg', 'fedprox', 'feddf']:
            metric = f"per_event.{event}.outage_rate"
            m, s, n = compute_means('ppo', method, metric)
            if n == 0:
                continue
            parts = []
            for op in OPERATORS:
                if np.isnan(m[op]):
                    parts.append(f"{'---':>12s}")
                else:
                    parts.append(f"{m[op]:.3f}±{s[op]:.3f}")
            lines.append(f"  {method_labels[method]:10s} {' '.join(parts)}")

    # ── Key summary numbers for abstract/text ──
    lines.append(f"\n{'─' * 70}")
    lines.append("KEY SUMMARY NUMBERS FOR ABSTRACT / SECTION TEXT")
    lines.append(f"{'─' * 70}")
    for algo in algos:
        local_m, _, _ = compute_means(algo, 'local')
        local_g = np.mean([local_m[op] for op in OPERATORS if not np.isnan(local_m[op])])
        feddf_m, _, _ = compute_means(algo, 'feddf')
        feddf_g = np.mean([feddf_m[op] for op in OPERATORS if not np.isnan(feddf_m[op])])
        fedavg_m, _, _ = compute_means(algo, 'fedavg')
        fedavg_g = np.mean([fedavg_m[op] for op in OPERATORS if not np.isnan(fedavg_m[op])])

        pct_vs_local = (feddf_g - local_g) / local_g * 100
        pct_vs_fedavg = (feddf_g - fedavg_g) / fedavg_g * 100

        lines.append(f"\n  {algo_labels[algo]}:")
        lines.append(f"    Local  global mean = {local_g:.4f}")
        lines.append(f"    FedAvg global mean = {fedavg_g:.4f}")
        lines.append(f"    FedDF  global mean = {feddf_g:.4f}")
        lines.append(f"    FRAISED vs Local:  {pct_vs_local:+.1f}%")
        lines.append(f"    FRAISED vs FedAvg: {pct_vs_fedavg:+.1f}%")

    # ── Cohen's d effect sizes ──
    lines.append(f"\n{'─' * 70}")
    lines.append("EFFECT SIZES (Cohen's d): FRAISED vs Local")
    lines.append(f"{'─' * 70}")
    for algo in algos:
        ds = []
        for op in OPERATORS:
            local_vals = []
            feddf_vals = []
            for seed in SEEDS:
                ld = load_operator_data(algo, 'local', seed)
                fd = load_operator_data(algo, 'feddf', seed)
                if ld and op in ld:
                    local_vals.append(ld[op])
                if fd and op in fd:
                    feddf_vals.append(fd[op])
            if local_vals and feddf_vals:
                pooled_std = np.sqrt((np.var(local_vals) + np.var(feddf_vals)) / 2)
                if pooled_std > 1e-6:
                    d = (np.mean(local_vals) - np.mean(feddf_vals)) / pooled_std
                    ds.append(d)
                    lines.append(f"  {algo_labels[algo]:5s} {op}: d = {d:.2f}")
                else:
                    lines.append(f"  {algo_labels[algo]:5s} {op}: d = N/A (near-zero variance)")
        if ds:
            lines.append(f"  {algo_labels[algo]:5s} range: d = {min(ds):.2f} – {max(ds):.2f}")

    # Write to file
    output = "\n".join(lines)
    print(output)
    txt_path = os.path.join(OUT_DIR, "updated_table_numbers.txt")
    with open(txt_path, 'w') as f:
        f.write(output)
    print(f"\n[OK] Saved {txt_path}")


# ── Main ──
if __name__ == '__main__':
    if not os.path.isdir(RESULTS_DIR):
        print(f"ERROR: Results directory not found: {RESULTS_DIR}")
        print("Make sure you run this from WSL with the campaign results in place.")
        sys.exit(1)

    print("=" * 60)
    print("Generating Figures 5-6 and updated table numbers")
    print("from campaign (10 seeds × 3 algos × 5 methods)")
    print("=" * 60)

    gen_figure_5()
    gen_figure_6()
    print()
    gen_table_numbers()

    print("\n" + "=" * 60)
    print("Done! Check ~/frl-amf-paper/figures/ for:")
    print("  - figure_5_federation_effect.pdf")
    print("  - figure_6_per_event_outage.pdf")
    print("  - updated_table_numbers.txt")
    print("=" * 60)
