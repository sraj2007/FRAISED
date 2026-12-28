#!/usr/bin/env python3
"""
Generate paper figures from campaign training returns.
Publication-quality IEEE style matching federation delta figure conventions.

Run from: ~/frl-amf-paper/
Usage: python generate_plots.py
Output: figures/ directory


     FRAISED label. Legend in blank space (bottom row = 2 subplots + legend area).
"""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from collections import defaultdict

# ── Paths ─────────────────────────────────────────────────────────
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
CAMPAIGN_DIR = os.path.join(SCRIPT_DIR, "results", "campaign")
if not os.path.isdir(CAMPAIGN_DIR):
    print(f"ERROR: {CAMPAIGN_DIR} not found.")
    sys.exit(1)

OUTDIR = os.path.join(SCRIPT_DIR, "figures")
os.makedirs(OUTDIR, exist_ok=True)

ops = ["Op-A", "Op-B", "Op-C", "Op-D", "Op-E"]
OP_TITLES = {
    "Op-A": "Op-A (national)",
    "Op-B": "Op-B (urban mobile)",
    "Op-C": "Op-C (IoT MVNO)",
    "Op-D": "Op-D (industrial)",
    "Op-E": "Op-E (rural/regional)",
}
SEEDS = list(range(10))
EPISODES_PER_ROUND = 25
ROUNDS = 50
TOTAL_EPISODES = EPISODES_PER_ROUND * ROUNDS  # 1250

# ── Style — same as federation delta script ───────────────────────
matplotlib.rcParams.update({
    "font.family": "Liberation Sans",
    "pdf.fonttype": 42,
    "font.size": 8,
})

METHOD_COLORS = {
    "local":   "#7f7f7f",
    "fedavg":  "#D55E00",
    "fedprox": "#0072B2",
    "feddf":   "#007A5A",
}
METHOD_LABELS = {
    "local": "Local",
    "fedavg": "FedAvg",
    "fedprox": "FedProx",
    "feddf": "FRAISED",
}


# ── Load training returns ────────────────────────────────────────

def load_training_returns(algo, method):
    all_data = defaultdict(list)
    for seed in SEEDS:
        rid = f"{algo}_{method}_s{seed}"
        tr_path = os.path.join(CAMPAIGN_DIR, rid, "training_returns.json")
        if not os.path.isfile(tr_path):
            continue
        with open(tr_path) as f:
            data = json.load(f)

        if method == "local":
            for op_name in ops:
                if op_name in data:
                    flat = []
                    for round_returns in data[op_name]:
                        flat.extend(round_returns)
                    all_data[op_name].append(flat)
        else:
            for op_name in ops:
                flat = []
                for round_entry in data:
                    if op_name in round_entry:
                        flat.extend(round_entry[op_name])
                if flat:
                    all_data[op_name].append(flat)

    result = {}
    for op_name, seed_data in all_data.items():
        if seed_data:
            min_len = min(len(s) for s in seed_data)
            result[op_name] = np.array([s[:min_len] for s in seed_data])
    return result


def rolling_mean(arr, window=25):
    def _rolling_1d(x, w):
        n = len(x)
        out = np.empty(n)
        for i in range(n):
            lo = max(0, i - w // 2)
            hi = min(n, i + w // 2 + 1)
            out[i] = np.mean(x[lo:hi])
        return out

    if arr.ndim == 1:
        return _rolling_1d(arr, window)
    out = np.zeros_like(arr)
    for i in range(arr.shape[0]):
        out[i] = _rolling_1d(arr[i], window)
    return out


def load_heldout(algo, method, metric="outage_rate"):
    result = defaultdict(list)
    for seed in SEEDS:
        rid = f"{algo}_{method}_s{seed}"
        rpath = os.path.join(CAMPAIGN_DIR, rid, "results.json")
        if not os.path.isfile(rpath):
            continue
        with open(rpath) as f:
            data = json.load(f)
        if method == "local":
            for entry in data:
                op_name = entry["operator"]
                result[op_name].append(entry["heldout"][metric])
        else:
            if "heldout" in data:
                for op_name, metrics in data["heldout"].items():
                    result[op_name].append(metrics[metric])
    return result


# ══════════════════════════════════════════════════════════════════
# Learning curves: 3 top + 2 bottom + legend in blank space
# ══════════════════════════════════════════════════════════════════

def plot_learning_curves(algo, methods, title_algo, filename):
    print(f"Generating {filename} ...")
    fig = plt.figure(figsize=(7.16, 4.5), facecolor="white")
    # Top row: 3 subplots across 6 cols
    # Bottom row: 2 subplots in cols 0-3, cols 4-5 blank for legend
    gs = gridspec.GridSpec(2, 6, hspace=0.45, wspace=0.50,
                           left=0.08, right=0.97, top=0.93, bottom=0.12)

    ax_positions = [
        (gs[0, 0:2], "Op-A"),
        (gs[0, 2:4], "Op-B"),
        (gs[0, 4:6], "Op-C"),
        (gs[1, 0:2], "Op-D"),
        (gs[1, 2:4], "Op-E"),
        # gs[1, 5:6] = blank for legend + annotation
    ]

    legend_handles = []
    legend_labels = []
    SMOOTH_WINDOW = 25

    for gs_pos, op in ax_positions:
        ax = fig.add_subplot(gs_pos)

        for method in methods:
            data = load_training_returns(algo, method)
            if op not in data or len(data[op]) == 0:
                continue

            arr = data[op]
            n_episodes = arr.shape[1]
            x = np.arange(n_episodes)

            smoothed = rolling_mean(arr, window=SMOOTH_WINDOW)
            mean_curve = np.mean(smoothed, axis=0)
            std_curve = np.std(smoothed, axis=0)

            color = METHOD_COLORS[method]
            lw = 1.4 if method == "feddf" else 1.0
            line, = ax.plot(x, mean_curve, color=color, linewidth=lw, zorder=3)
            ax.fill_between(x, mean_curve - std_curve, mean_curve + std_curve,
                            color=color, alpha=0.18, zorder=1)

            if METHOD_LABELS[method] not in legend_labels:
                legend_handles.append(line)
                legend_labels.append(METHOD_LABELS[method])

        ax.set_title(OP_TITLES[op], fontsize=9, fontweight="bold", pad=4)
        ax.set_xlim(0, TOTAL_EPISODES)
        ax.tick_params(length=2.5, width=0.6, pad=2)
        ax.yaxis.set_major_locator(plt.MaxNLocator(5))
        ax.xaxis.set_major_locator(plt.MaxNLocator(4))

        # Clean spines — same as federation delta script
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.grid(axis="y", color="#D9D9D9", lw=0.5, zorder=0)
        ax.set_axisbelow(True)

        # Axis labels only on edges
        if op in ("Op-D", "Op-E"):
            ax.set_xlabel("Training episode", fontsize=8)
        if op in ("Op-A", "Op-D"):
            ax.set_ylabel("Episode return", fontsize=8)

    # Legend in blank space (right of Op-E)
    fig.legend(legend_handles, legend_labels,
               loc="upper left",
               bbox_to_anchor=(0.70, 0.42),
               frameon=False, fontsize=8,
               handlelength=1.8, labelspacing=0.5)

    # Annotation below legend
    fig.text(0.85, 0.12,
             "Lines: mean over 10 seeds\nShaded: \u00b11 SD",
             ha="center", va="bottom", fontsize=7, color="#444444")

    fig.savefig(os.path.join(OUTDIR, filename), facecolor="white")
    plt.close()


# DQN — 4 methods
plot_learning_curves("dqn",
    ["local", "fedavg", "fedprox", "feddf"],
    "DQN", "fig_training_return_dqn.pdf")

# DDQN — 4 methods
plot_learning_curves("ddqn",
    ["local", "fedavg", "fedprox", "feddf"],
    "DDQN", "fig_training_return_ddqn.pdf")

# PPO — 3 methods (no FRAISED)
plot_learning_curves("ppo",
    ["local", "fedavg", "fedprox"],
    "PPO", "fig_training_return_ppo.pdf")


# ══════════════════════════════════════════════════════════════════
# Fig: Federation delta — same style as original clean script
# ══════════════════════════════════════════════════════════════════
print("Generating fig_federation_delta_dqn.pdf ...")

fed_methods = ["fedavg", "fedprox", "feddf"]
fed_labels = {"fedavg": "FedAvg", "fedprox": "FedProx", "feddf": "FRAISED"}
fed_colors = {"fedavg": "#D55E00", "fedprox": "#0072B2", "feddf": "#007A5A"}

fig, ax = plt.subplots(figsize=(3.5, 2.75), facecolor="white")
x = np.arange(5)
w = 0.26

# Compute deltas from campaign data
delta_data = {}
for method in fed_methods:
    deltas = []
    for op in ops:
        local_vals = load_heldout("dqn", "local", "outage_rate")
        method_vals = load_heldout("dqn", method, "outage_rate")
        local_mean = np.mean(local_vals[op]) if op in local_vals else 0
        method_mean = np.mean(method_vals[op]) if op in method_vals else 0
        deltas.append(local_mean - method_mean)
    delta_data[fed_labels[method]] = deltas

ax.axhspan(-0.2, 0, color="#D55E00", alpha=0.07, lw=0, zorder=0)
ax.grid(axis="y", color="#D9D9D9", lw=0.5, zorder=0)
ax.set_axisbelow(True)

for i, (m, v) in enumerate(delta_data.items()):
    xs = x + (i - 1) * w
    color = list(fed_colors.values())[i]
    ax.bar(xs, v, w * 0.92, color=color, zorder=3)
    for xi, vi in zip(xs, v):
        off = 0.004 if vi >= 0 else -0.004
        ax.text(xi, vi + off, f"{vi:.3f}".replace("-", "\u2212"), rotation=90,
                fontsize=7.3, ha="center",
                va="bottom" if vi >= 0 else "top", zorder=4)

ax.axhline(0, color="black", lw=0.9, zorder=4)
ax.set_xticks(x)
ax.set_xticklabels(ops, fontsize=8)
ax.set_ylim(-0.135, 0.135)
ax.set_yticks(np.arange(-0.10, 0.11, 0.05))
ax.set_yticklabels([f"{t:.2f}".replace("-", "\u2212")
                     for t in np.arange(-0.10, 0.11, 0.05)], fontsize=8)
ax.set_ylabel("Absolute outage-rate reduction\nvs. Local (+ helps, \u2212 harms)",
              fontsize=7.6, labelpad=3)
ax.set_xlabel("Operator", fontsize=8, labelpad=2)
ax.set_xlim(-0.55, 4.55)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.tick_params(length=2.5, width=0.6, pad=2)

from matplotlib.patches import Patch
fig.legend(handles=[Patch(color=c, label=l)
                     for l, c in zip(delta_data.keys(), fed_colors.values())],
           loc="upper center", ncol=3, frameon=False, fontsize=8,
           handlelength=1.1, columnspacing=1.6,
           bbox_to_anchor=(0.56, 1.0), borderaxespad=0.2)

fig.text(0.97, 0.03,
         "DQN, mean over 10 seeds; reduction = Local \u2212 method outage",
         ha="right", va="bottom", fontsize=6.8, color="#444444")
fig.subplots_adjust(left=0.2, right=0.97, top=0.9, bottom=0.22)
fig.savefig(os.path.join(OUTDIR, "fig_federation_delta_dqn.pdf"), facecolor="white")
plt.close()


# ══════════════════════════════════════════════════════════════════
# Fig: Per-event transfer
# ══════════════════════════════════════════════════════════════════
for candidate in [
    os.path.join(SCRIPT_DIR, "results", "campaign_per_event.csv"),
    os.path.join(SCRIPT_DIR, "campaign_per_event.csv"),
]:
    if os.path.isfile(candidate):
        PER_EVENT = candidate
        break
else:
    PER_EVENT = None

if PER_EVENT:
    import csv
    print(f"Generating fig_transfer_flood_context_dqn.pdf ...")
    pe_rows = []
    with open(PER_EVENT) as f:
        for r in csv.DictReader(f):
            r["seed"] = int(r["seed"])
            r["outage_rate"] = float(r["outage_rate"])
            pe_rows.append(r)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 3.0), facecolor="white")

    methods_bar = ["local", "fedavg", "fedprox", "feddf"]
    bar_colors = [METHOD_COLORS[m] for m in methods_bar]
    bar_labels = [METHOD_LABELS[m] for m in methods_bar]
    n = len(methods_bar)
    total_width = 0.75
    width = total_width / n

    for ax, event, title, ylabel in [
        (ax1, "reg_flood", "Registration Flood (CPU-bound)", "Flood outage rate"),
        (ax2, "context_surge", "UE Context Burst (MEM-bound)", "UE context burst outage rate"),
    ]:
        x = np.arange(len(ops))
        for j, method in enumerate(methods_bar):
            vals, errs = [], []
            for op in ops:
                seed_vals = [r["outage_rate"] for r in pe_rows
                             if r["algo"] == "dqn" and r["method"] == method
                             and r["event_type"] == event and r["operator"] == op]
                vals.append(np.mean(seed_vals) if seed_vals else 0)
                errs.append(np.std(seed_vals) if seed_vals else 0)
            pos = x - total_width / 2 + width * (j + 0.5)
            ax.bar(pos, vals, width * 0.85,
                   yerr=errs, capsize=2,
                   color=bar_colors[j], label=bar_labels[j],
                   edgecolor="white", linewidth=0.5,
                   error_kw={"linewidth": 0.8, "capthick": 0.8}, zorder=3)

        ax.set_title(title, fontsize=9, fontweight="bold", pad=4)
        ax.set_xlabel("Operator", fontsize=8, labelpad=2)
        ax.set_ylabel(ylabel, fontsize=8)
        ax.set_xticks(x)
        ax.set_xticklabels(ops, fontsize=8)
        ax.set_ylim(0, 0.8)
        ax.grid(axis="y", color="#D9D9D9", lw=0.5, zorder=0)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.tick_params(length=2.5, width=0.6, pad=2)
        ax.legend(fontsize=7, loc="upper right", frameon=False)

    fig.text(0.98, 0.01,
             "DQN, mean over 10 seeds; error bars = \u00b11 SD",
             ha="right", va="bottom", fontsize=6.8, color="#444444")
    plt.tight_layout()
    fig.savefig(os.path.join(OUTDIR, "fig_transfer_flood_context_dqn.pdf"), facecolor="white")
    plt.close()
else:
    print("SKIPPED transfer plot (no per-event CSV)")


print(f"\nDone! All figures saved to {OUTDIR}/")
for f in sorted(os.listdir(OUTDIR)):
    if f.endswith(".pdf"):
        print(f"  {f}")
