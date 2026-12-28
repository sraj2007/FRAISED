#!/usr/bin/env python3
"""
Generate Figure 8 (ablation bar chart) and Table 16 numbers
from ablation results.

Run from WSL (after run_ablation.py completes):
    python gen_fig8_ablation.py

Output:
    ~/frl-amf-paper/figures/figure_8_ablation.pdf
    ~/frl-amf-paper/figures/updated_table16_numbers.txt
"""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import rcParams

# ── Paths ──
ABLATION_DIR = os.path.expanduser("results/ablation")
CAMPAIGN_DIR = os.path.expanduser("results/campaign")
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
    'xtick.labelsize': 8,
    'ytick.labelsize': 9,
    'legend.fontsize': 8,
    'figure.dpi': 300,
})

# ── Ablation conditions (in Table 16 order) ──
CONDITIONS = [
    # (dir_prefix, display_label, category)
    ("feddf_baseline",  "FRAISED\n(Full)",     "Structural"),
    ("no_distill",      "No\nDistill.",          "Structural"),
    ("single_teacher",  "Single\nTeacher",       "Structural"),
    ("random_proxy",    "Random\nProxy",         "Structural"),
    ("tau_0.5",         "τ=0.5",                 "Temperature"),
    ("tau_1.0",         "τ=1.0",                 "Temperature"),
    ("tau_5.0",         "τ=5.0",                 "Temperature"),
    ("n_100",           "n=100",                 "Proxy size"),
    ("n_250",           "n=250",                 "Proxy size"),
    ("n_1000",          "n=1000",                "Proxy size"),
]


def load_condition_means(cond_prefix):
    """Load heldout outage rates for a condition, return (mean, std) across operators."""
    all_means = []

    for seed in SEEDS:
        if cond_prefix == "feddf_baseline":
            # Baseline from main campaign
            rpath = os.path.join(CAMPAIGN_DIR, f"dqn_feddf_s{seed}", "results.json")
        else:
            rpath = os.path.join(ABLATION_DIR, f"ablation_{cond_prefix}_s{seed}", "results.json")

        if not os.path.exists(rpath):
            continue

        with open(rpath) as f:
            data = json.load(f)

        if "heldout" not in data:
            continue

        # Mean across all operators
        op_rates = []
        for op in OPERATORS:
            if op in data["heldout"]:
                op_rates.append(data["heldout"][op]["outage_rate"])
        if op_rates:
            all_means.append(np.mean(op_rates))

    if not all_means:
        return np.nan, np.nan, 0

    return np.mean(all_means), np.std(all_means), len(all_means)


def gen_figure_8():
    """Generate Figure 8: ablation bar chart."""
    labels = []
    means = []
    stds = []
    colors = []
    n_seeds_list = []

    color_map = {
        "Structural": '#3498DB',
        "Temperature": '#E74C3C',
        "Proxy size": '#27AE60',
    }

    for cond_prefix, label, category in CONDITIONS:
        m, s, n = load_condition_means(cond_prefix)
        labels.append(label)
        means.append(m)
        stds.append(s)
        colors.append(color_map[category])
        n_seeds_list.append(n)

    # Check for missing data
    missing = [CONDITIONS[i][0] for i, n in enumerate(n_seeds_list) if n == 0]
    if missing:
        print(f"WARNING: Missing data for conditions: {missing}")

    fig, ax = plt.subplots(figsize=(7.0, 3.0))
    x = np.arange(len(labels))
    bars = ax.bar(x, means, yerr=stds, capsize=3,
                  color=colors, edgecolor='white', linewidth=0.5,
                  error_kw={'linewidth': 0.7})

    # Add value labels on top of bars
    for i, (m, s, n) in enumerate(zip(means, stds, n_seeds_list)):
        if not np.isnan(m):
            ax.text(i, m + s + 0.003, f'{m:.3f}', ha='center', va='bottom',
                    fontsize=7, fontweight='bold')
        else:
            ax.text(i, 0.01, '—', ha='center', va='bottom', fontsize=9, color='red')

    # Baseline dashed line
    baseline_m = means[0] if not np.isnan(means[0]) else 0.135
    ax.axhline(y=baseline_m, color='black', linewidth=0.8, linestyle='--', alpha=0.5)
    ax.text(len(labels) - 0.5, baseline_m + 0.002, f'Baseline ({baseline_m:.3f})',
            fontsize=7, ha='right', va='bottom', style='italic')

    # Category separators
    ax.axvline(x=3.5, color='gray', linewidth=0.5, linestyle=':')
    ax.axvline(x=6.5, color='gray', linewidth=0.5, linestyle=':')

    # Category labels at top
    ax.text(1.5, ax.get_ylim()[1] * 0.95, 'Structural', ha='center',
            fontsize=8, style='italic', color='gray')
    ax.text(5.0, ax.get_ylim()[1] * 0.95, 'Temperature', ha='center',
            fontsize=8, style='italic', color='gray')
    ax.text(8.0, ax.get_ylim()[1] * 0.95, 'Proxy Size', ha='center',
            fontsize=8, style='italic', color='gray')

    ax.set_ylabel('Mean Outage Rate (across all operators)')
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=0)
    ax.set_ylim(0, max(m for m in means if not np.isnan(m)) * 1.25 if any(not np.isnan(m) for m in means) else 0.3)
    ax.grid(axis='y', alpha=0.3, linewidth=0.5)
    ax.set_axisbelow(True)

    plt.tight_layout()
    outpath = os.path.join(OUT_DIR, "figure_8_ablation.pdf")
    fig.savefig(outpath, format='pdf', bbox_inches='tight')
    plt.close()
    print(f"[OK] Saved {outpath}")


def gen_table16():
    """Print Table 16 numbers."""
    lines = []
    lines.append("=" * 70)
    lines.append("TABLE 16: Ablation Results (DQN, 10 seeds)")
    lines.append("Default: FRAISED with τ=2.0, 500 proxy states, full 5-client ensemble")
    lines.append("=" * 70)
    lines.append(f"\n{'Category':12s} {'Condition':20s} {'Mean Outage':>12s} {'Std':>8s} {'Seeds':>6s}")
    lines.append("-" * 60)

    for cond_prefix, label, category in CONDITIONS:
        m, s, n = load_condition_means(cond_prefix)
        label_clean = label.replace('\n', ' ')
        if np.isnan(m):
            lines.append(f"  {category:10s} {label_clean:20s} {'—':>12s} {'—':>8s} {'n=0':>6s}")
        else:
            lines.append(f"  {category:10s} {label_clean:20s} {m:12.3f} {s:8.3f} {'n='+str(n):>6s}")

    # Per-operator breakdown
    lines.append(f"\n{'─' * 70}")
    lines.append("Per-operator breakdown:")
    for cond_prefix, label, category in CONDITIONS:
        label_clean = label.replace('\n', ' ')
        op_means = {op: [] for op in OPERATORS}

        for seed in SEEDS:
            if cond_prefix == "feddf_baseline":
                rpath = os.path.join(CAMPAIGN_DIR, f"dqn_feddf_s{seed}", "results.json")
            else:
                rpath = os.path.join(ABLATION_DIR, f"ablation_{cond_prefix}_s{seed}", "results.json")

            if not os.path.exists(rpath):
                continue

            with open(rpath) as f:
                data = json.load(f)
            if "heldout" not in data:
                continue

            for op in OPERATORS:
                if op in data["heldout"]:
                    op_means[op].append(data["heldout"][op]["outage_rate"])

        parts = []
        for op in OPERATORS:
            if op_means[op]:
                parts.append(f"{op}={np.mean(op_means[op]):.3f}±{np.std(op_means[op]):.3f}")
            else:
                parts.append(f"{op}=—")
        lines.append(f"  {label_clean:20s}: {' | '.join(parts)}")

    output = "\n".join(lines)
    print(output)

    txt_path = os.path.join(OUT_DIR, "updated_table16_numbers.txt")
    with open(txt_path, 'w') as f:
        f.write(output)
    print(f"\n[OK] Saved {txt_path}")


if __name__ == '__main__':
    # Check that at least the baseline exists
    test_path = os.path.join(CAMPAIGN_DIR, "dqn_feddf_s0", "results.json")
    if not os.path.exists(test_path):
        print(f"ERROR: Baseline results not found at {CAMPAIGN_DIR}")
        print("Make sure campaign results are in place.")
        sys.exit(1)

    print("=" * 60)
    print("Generating Figure 8 and Table 16 from ablation results")
    print("=" * 60)

    gen_figure_8()
    print()
    gen_table16()

    print("\n" + "=" * 60)
    print("Done! Check ~/frl-amf-paper/figures/ for:")
    print("  - figure_8_ablation.pdf")
    print("  - updated_table16_numbers.txt")
    print("=" * 60)
