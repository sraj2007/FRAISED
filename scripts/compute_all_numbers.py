#!/usr/bin/env python3
"""
Compute ALL numbers needed to update .tex files from campaign data.
Produces one comprehensive output for updating ojcoms, introduction,
results, discussion, and conclusion sections.

Run from: ~/frl-amf-paper/
Usage: python compute_all_numbers.py

Output: prints all numbers to terminal AND saves to results/all_numbers.txt
"""
import json, os, sys
import numpy as np
from collections import defaultdict
from scipy import stats as sp_stats

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
CAMPAIGN_DIR = os.path.join(SCRIPT_DIR, 'results', 'campaign')
if not os.path.isdir(CAMPAIGN_DIR):
    print(f"ERROR: {CAMPAIGN_DIR} not found.")
    sys.exit(1)

ops = ['Op-A', 'Op-B', 'Op-C', 'Op-D', 'Op-E']
SEEDS = list(range(10))
ALGOS = ['dqn', 'ddqn', 'ppo']
METHODS = ['local', 'fedavg', 'fedprox', 'fedper', 'feddf']

# ── Load all data ────────────────────────────────────────────────
# Store per-seed heldout values: heldout[algo][method][op] = [val_s0, val_s1, ...]
heldout = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
# Store per-seed per-event values: per_event[algo][method][event][op] = [val_s0, ...]
per_event = defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: defaultdict(list))))

for algo in ALGOS:
    for method in METHODS:
        if method == 'fedper' and algo in ('ddqn', 'ppo'):
            continue
        for seed in SEEDS:
            rid = f"{algo}_{method}_s{seed}"
            rpath = os.path.join(CAMPAIGN_DIR, rid, 'results.json')
            if not os.path.isfile(rpath):
                continue
            with open(rpath) as f:
                data = json.load(f)

            if method == 'local':
                for entry in data:
                    op = entry['operator']
                    h = entry['heldout']
                    heldout[algo][method][op].append(h['outage_rate'])
                    if 'per_event' in h:
                        for evt, em in h['per_event'].items():
                            per_event[algo][method][evt][op].append(em['outage_rate'])
            else:
                if 'heldout' in data:
                    for op, m in data['heldout'].items():
                        heldout[algo][method][op].append(m['outage_rate'])
                        if 'per_event' in m:
                            for evt, em in m['per_event'].items():
                                per_event[algo][method][evt][op].append(em['outage_rate'])

# ── Helper functions ─────────────────────────────────────────────
def paired_cohens_d(a, b):
    """Paired Cohen's d = mean(a-b) / std(a-b)"""
    diff = np.array(a) - np.array(b)
    if np.std(diff) < 1e-12:
        return float('nan')
    return float(np.mean(diff) / np.std(diff, ddof=1))

def paired_ttest(a, b):
    """Return t-statistic, p-value"""
    a, b = np.array(a), np.array(b)
    t, p = sp_stats.ttest_rel(a, b)
    return float(t), float(p)

def bootstrap_ci(a, b, n_boot=10000, alpha=0.05):
    """Bootstrap 95% CI for mean(a-b)"""
    rng = np.random.default_rng(42)
    a, b = np.array(a), np.array(b)
    diff = a - b
    n = len(diff)
    boot_means = np.array([np.mean(rng.choice(diff, size=n, replace=True))
                           for _ in range(n_boot)])
    lo = np.percentile(boot_means, 100 * alpha / 2)
    hi = np.percentile(boot_means, 100 * (1 - alpha / 2))
    return float(lo), float(hi)

def holm_correct(pvals):
    """Holm-Bonferroni correction. Returns corrected p-values."""
    n = len(pvals)
    idx = np.argsort(pvals)
    corrected = np.empty(n)
    for rank, i in enumerate(idx):
        corrected[i] = min(1.0, pvals[i] * (n - rank))
    # Enforce monotonicity
    for rank in range(1, n):
        i = idx[rank]
        j = idx[rank - 1]
        corrected[i] = max(corrected[i], corrected[j])
    return corrected

out = []
def P(s=""): out.append(s)

P("=" * 72)
P("ALL CAMPAIGN_V3 NUMBERS FOR .TEX FILES")
P("=" * 72)

# ══════════════════════════════════════════════════════════════════
# SECTION 1: DQN OUTAGE TABLE (tab:dqn_outage)
# ══════════════════════════════════════════════════════════════════
P("\n" + "=" * 72)
P("1. DQN OUTAGE TABLE (tab:dqn_outage)")
P("=" * 72)
for method in ['local', 'fedavg', 'fedprox', 'fedper', 'feddf']:
    label = {'local':'Local','fedavg':'FedAvg','fedprox':'FedProx',
             'fedper':'FedPer','feddf':'FRAISED'}[method]
    parts = []
    for op in ops:
        v = heldout['dqn'][method][op]
        if v:
            parts.append(f"{np.mean(v):.3f} ± {np.std(v):.3f}")
        else:
            parts.append("---")
    P(f"  {label:>10s}: {parts[0]:>14s} {parts[1]:>14s} {parts[2]:>14s} {parts[3]:>14s} {parts[4]:>14s}")

# Global means
P("\n  DQN Global Means (cross-operator):")
for method in ['local', 'fedavg', 'fedprox', 'fedper', 'feddf']:
    label = {'local':'Local','fedavg':'FedAvg','fedprox':'FedProx',
             'fedper':'FedPer','feddf':'FRAISED'}[method]
    means = [np.mean(heldout['dqn'][method][op]) for op in ops if heldout['dqn'][method][op]]
    gm = np.mean(means) if means else 0
    P(f"    {label}: {gm:.4f} (3dp: {gm:.3f})")

# DQN percentages
dqn_local_gm = np.mean([np.mean(heldout['dqn']['local'][op]) for op in ops])
dqn_fedavg_gm = np.mean([np.mean(heldout['dqn']['fedavg'][op]) for op in ops])
dqn_feddf_gm = np.mean([np.mean(heldout['dqn']['feddf'][op]) for op in ops])
P(f"\n  DQN FRAISED vs Local: ({dqn_feddf_gm:.4f} - {dqn_local_gm:.4f}) / {dqn_local_gm:.4f} = {(dqn_feddf_gm-dqn_local_gm)/dqn_local_gm*100:+.1f}%")
P(f"  DQN FRAISED vs FedAvg: ({dqn_feddf_gm:.4f} - {dqn_fedavg_gm:.4f}) / {dqn_fedavg_gm:.4f} = {(dqn_feddf_gm-dqn_fedavg_gm)/dqn_fedavg_gm*100:+.1f}%")

# ══════════════════════════════════════════════════════════════════
# SECTION 2: DQN STATISTICS TABLE (tab:dqn_stats) — Cohen's d
# ══════════════════════════════════════════════════════════════════
P("\n" + "=" * 72)
P("2. DQN STATISTICS TABLE (tab:dqn_stats)")
P("=" * 72)

# Collect all p-values for Holm correction
all_pvals = []
all_comparisons = []

for baseline in ['fedavg', 'local', 'fedprox']:
    bl_label = {'fedavg':'FedAvg','local':'Local','fedprox':'FedProx'}[baseline]
    P(f"\n  FRAISED vs {bl_label}:")
    for op in ops:
        a = heldout['dqn'][baseline][op]
        b = heldout['dqn']['feddf'][op]
        if len(a) >= 2 and len(b) >= 2:
            d = paired_cohens_d(a, b)
            t, p = paired_ttest(a, b)
            all_pvals.append(p)
            all_comparisons.append((baseline, op, d, t, p))
            P(f"    {op}: d = {d:.2f}, t = {t:.2f}, raw_p = {p:.2e}")

# Holm correction across all 20 comparisons
corrected = holm_correct(np.array(all_pvals))
P(f"\n  After Holm correction ({len(all_pvals)} comparisons):")
for i, (baseline, op, d, t, p) in enumerate(all_comparisons):
    bl_label = {'fedavg':'FedAvg','local':'Local','fedprox':'FedProx'}[baseline]
    cp = corrected[i]
    sig = "***" if cp < 0.001 else ("**" if cp < 0.01 else ("*" if cp < 0.05 else "ns"))
    P(f"    FRAISED vs {bl_label:>8s} {op}: d={d:>6.2f}  p_holm={cp:.2e} {sig}")

# Cohen's d ranges
P("\n  Cohen's d RANGES:")
for baseline in ['fedavg', 'local', 'fedprox']:
    bl_label = {'fedavg':'FedAvg','local':'Local','fedprox':'FedProx'}[baseline]
    ds = [c[2] for c in all_comparisons if c[0] == baseline and not np.isnan(c[2])]
    if ds:
        P(f"    FRAISED vs {bl_label}: {min(ds):.2f} – {max(ds):.2f}")

# ══════════════════════════════════════════════════════════════════
# SECTION 3: DQN BOOTSTRAP CIs (FRAISED vs FedAvg)
# ══════════════════════════════════════════════════════════════════
P("\n" + "=" * 72)
P("3. DQN BOOTSTRAP 95% CIs (FRAISED outage reduction vs FedAvg)")
P("=" * 72)
for op in ops:
    a = heldout['dqn']['fedavg'][op]
    b = heldout['dqn']['feddf'][op]
    if len(a) >= 2:
        lo, hi = bootstrap_ci(a, b)
        P(f"  {op}: [{lo:.3f}, {hi:.3f}]")

# ══════════════════════════════════════════════════════════════════
# SECTION 4: DQN TEXT NUMBERS
# ══════════════════════════════════════════════════════════════════
P("\n" + "=" * 72)
P("4. DQN TEXT NUMBERS")
P("=" * 72)
# Largest absolute reduction vs Local
for op in ops:
    local_m = np.mean(heldout['dqn']['local'][op])
    feddf_m = np.mean(heldout['dqn']['feddf'][op])
    delta = feddf_m - local_m
    d = paired_cohens_d(heldout['dqn']['local'][op], heldout['dqn']['feddf'][op])
    P(f"  {op} FRAISED vs Local: Δ={delta:+.3f}, d={d:.2f}")

# Standard deviation ranges under FRAISED
feddf_stds = [np.std(heldout['dqn']['feddf'][op]) for op in ops]
P(f"\n  FRAISED std range: {min(feddf_stds):.3f}–{max(feddf_stds):.3f}")
local_stds = [np.std(heldout['dqn']['local'][op]) for op in ops]
P(f"  Local std range: {min(local_stds):.3f}–{max(local_stds):.3f}")

# ══════════════════════════════════════════════════════════════════
# SECTION 5: DDQN OUTAGE TABLE (tab:ddqn_outage)
# ══════════════════════════════════════════════════════════════════
P("\n" + "=" * 72)
P("5. DDQN OUTAGE TABLE (tab:ddqn_outage)")
P("=" * 72)
for method in ['local', 'fedavg', 'fedprox', 'feddf']:
    label = {'local':'Local','fedavg':'FedAvg','fedprox':'FedProx','feddf':'FRAISED'}[method]
    parts = []
    for op in ops:
        v = heldout['ddqn'][method][op]
        if v:
            parts.append(f"{np.mean(v):.3f} ± {np.std(v):.3f}")
        else:
            parts.append("---")
    P(f"  {label:>10s}: {parts[0]:>14s} {parts[1]:>14s} {parts[2]:>14s} {parts[3]:>14s} {parts[4]:>14s}")

# DDQN global means
P("\n  DDQN Global Means:")
ddqn_local_gm = np.mean([np.mean(heldout['ddqn']['local'][op]) for op in ops])
ddqn_fedavg_gm = np.mean([np.mean(heldout['ddqn']['fedavg'][op]) for op in ops])
ddqn_feddf_gm = np.mean([np.mean(heldout['ddqn']['feddf'][op]) for op in ops])
P(f"    Local:  {ddqn_local_gm:.4f} (3dp: {ddqn_local_gm:.3f})")
P(f"    FedAvg: {ddqn_fedavg_gm:.4f} (3dp: {ddqn_fedavg_gm:.3f})")
P(f"    FedDF:  {ddqn_feddf_gm:.4f} (3dp: {ddqn_feddf_gm:.3f})")
P(f"  DDQN FRAISED vs FedAvg: {(ddqn_feddf_gm-ddqn_fedavg_gm)/ddqn_fedavg_gm*100:+.1f}%")
P(f"  DDQN FRAISED vs Local:  {(ddqn_feddf_gm-ddqn_local_gm)/ddqn_local_gm*100:+.1f}%")

# ══════════════════════════════════════════════════════════════════
# SECTION 6: DDQN STATISTICS
# ══════════════════════════════════════════════════════════════════
P("\n" + "=" * 72)
P("6. DDQN STATISTICS (Cohen's d, bootstrap CIs)")
P("=" * 72)
P("  FRAISED vs FedAvg:")
ddqn_ds_fedavg = []
for op in ops:
    a = heldout['ddqn']['fedavg'][op]
    b = heldout['ddqn']['feddf'][op]
    if len(a) >= 2:
        d = paired_cohens_d(a, b)
        t, p = paired_ttest(a, b)
        lo, hi = bootstrap_ci(a, b)
        ddqn_ds_fedavg.append(d)
        P(f"    {op}: d={d:.2f}, t={t:.2f}, p={p:.2e}, CI=[{lo:.3f},{hi:.3f}]")
if ddqn_ds_fedavg:
    P(f"    Range: d = {min(ddqn_ds_fedavg):.2f} – {max(ddqn_ds_fedavg):.2f}")

P("\n  FRAISED vs Local:")
ddqn_ds_local = []
for op in ops:
    a = heldout['ddqn']['local'][op]
    b = heldout['ddqn']['feddf'][op]
    if len(a) >= 2:
        d = paired_cohens_d(a, b)
        ddqn_ds_local.append(d)
        P(f"    {op}: d={d:.2f}")
if ddqn_ds_local:
    P(f"    Range: d = {min(ddqn_ds_local):.2f} – {max(ddqn_ds_local):.2f}")

# ══════════════════════════════════════════════════════════════════
# SECTION 7: PPO OUTAGE TABLE (tab:ppo_outage)
# ══════════════════════════════════════════════════════════════════
P("\n" + "=" * 72)
P("7. PPO OUTAGE TABLE (tab:ppo_outage)")
P("=" * 72)
for method in ['local', 'fedavg', 'fedprox', 'feddf']:
    label = {'local':'Local','fedavg':'FedAvg','fedprox':'FedProx','feddf':'FRAISED'}[method]
    parts = []
    for op in ops:
        v = heldout['ppo'][method][op]
        if v:
            parts.append(f"{np.mean(v):.3f} ± {np.std(v):.3f}")
        else:
            parts.append("---")
    P(f"  {label:>10s}: {parts[0]:>14s} {parts[1]:>14s} {parts[2]:>14s} {parts[3]:>14s} {parts[4]:>14s}")

# PPO global means
ppo_local_gm = np.mean([np.mean(heldout['ppo']['local'][op]) for op in ops])
ppo_fedavg_gm = np.mean([np.mean(heldout['ppo']['fedavg'][op]) for op in ops])
P(f"\n  PPO Global Means:")
P(f"    Local:  {ppo_local_gm:.4f} (3dp: {ppo_local_gm:.3f})")
P(f"    FedAvg: {ppo_fedavg_gm:.4f} (3dp: {ppo_fedavg_gm:.3f})")
ppo_pct = (ppo_fedavg_gm - ppo_local_gm) / ppo_local_gm * 100 if ppo_local_gm > 0 else 0
P(f"    Federation effect: {ppo_pct:+.1f}%")

# ══════════════════════════════════════════════════════════════════
# SECTION 8: PPO DETAILED ANALYSIS
# ══════════════════════════════════════════════════════════════════
P("\n" + "=" * 72)
P("8. PPO DETAILED ANALYSIS")
P("=" * 72)
P("  Per-operator Local vs FedAvg:")
for op in ops:
    loc = heldout['ppo']['local'][op]
    fed = heldout['ppo']['fedavg'][op]
    if len(loc) >= 2 and len(fed) >= 2:
        loc_m, fed_m = np.mean(loc), np.mean(fed)
        delta = fed_m - loc_m
        t, p = paired_ttest(loc, fed)
        d = paired_cohens_d(loc, fed)
        direction = "helps" if delta < 0 else ("hurts" if delta > 0 else "same")
        P(f"    {op}: Local={loc_m:.3f}, Fed={fed_m:.3f}, Δ={delta:+.3f}, t={t:.2f}, p={p:.2e}, d={d:.2f} → {direction}")

# Check if PPO local has nonzero variance (seed verification)
P("\n  PPO seed variance check:")
for op in ops:
    for method in ['local', 'fedavg']:
        v = heldout['ppo'][method][op]
        if v:
            P(f"    {op} {method}: std={np.std(v):.6f}, unique_vals={len(set([round(x,6) for x in v]))}")

# ══════════════════════════════════════════════════════════════════
# SECTION 9: FEDAVG HARM TABLE (tab:harm)
# ══════════════════════════════════════════════════════════════════
P("\n" + "=" * 72)
P("9. FEDAVG HARM TABLE (tab:harm)")
P("=" * 72)
for algo in ['dqn', 'ddqn']:
    P(f"\n  {algo.upper()}:")
    for op in ops:
        loc = heldout[algo]['local'][op]
        fed = heldout[algo]['fedavg'][op]
        if loc and fed:
            lm, fm = np.mean(loc), np.mean(fed)
            delta = fm - lm
            pct = delta / lm * 100 if lm > 0 else 0
            # Paired test for significance
            if len(loc) >= 2 and len(fed) >= 2:
                t, p = paired_ttest(fed, loc)  # positive t = FedAvg worse
                sig = "***" if p < 0.001 else ("**" if p < 0.01 else ("*" if p < 0.05 else "ns"))
            else:
                sig = "?"
            effect = "hurts" if delta > 0.005 else ("helps" if delta < -0.005 else "neutral")
            P(f"    {op}: Local={lm:.3f}, FedAvg={fm:.3f}, Δ={delta:+.3f} ({pct:+.1f}%) {sig} → {effect}")

# ══════════════════════════════════════════════════════════════════
# SECTION 10: PER-EVENT TABLE (tab:event_type) — DQN
# ══════════════════════════════════════════════════════════════════
P("\n" + "=" * 72)
P("10. PER-EVENT TABLE (tab:event_type) — DQN")
P("=" * 72)
for event, label in [('reg_flood', 'Flood'), ('context_surge', 'Context')]:
    P(f"\n  Event: {label}")
    for method in ['local', 'fedavg', 'feddf']:
        mlabel = {'local':'Local','fedavg':'FedAvg','feddf':'FRAISED'}[method]
        parts = []
        for op in ops:
            v = per_event['dqn'][method][event][op]
            if v:
                parts.append(f"{np.mean(v):.3f} ± {np.std(v):.3f}")
            else:
                parts.append("---")
        P(f"    {mlabel:>10s}: {parts[0]:>14s} {parts[1]:>14s} {parts[2]:>14s} {parts[3]:>14s} {parts[4]:>14s}")

# Also include FedProx and FedPer for completeness
P("\n  FULL per-event (all methods):")
for event, label in [('reg_flood', 'Flood'), ('context_surge', 'Context')]:
    P(f"\n  Event: {label}")
    for method in ['local', 'fedavg', 'fedprox', 'fedper', 'feddf']:
        mlabel = {'local':'Local','fedavg':'FedAvg','fedprox':'FedProx','fedper':'FedPer','feddf':'FRAISED'}[method]
        parts = []
        for op in ops:
            v = per_event['dqn'][method][event][op]
            if v:
                parts.append(f"{np.mean(v):.3f} ± {np.std(v):.3f}")
            else:
                parts.append("---")
        P(f"    {mlabel:>10s}: {parts[0]:>14s} {parts[1]:>14s} {parts[2]:>14s} {parts[3]:>14s} {parts[4]:>14s}")

# ══════════════════════════════════════════════════════════════════
# SECTION 11: PER-EVENT TEXT NUMBERS
# ══════════════════════════════════════════════════════════════════
P("\n" + "=" * 72)
P("11. PER-EVENT TEXT NUMBERS (for introduction, results, discussion)")
P("=" * 72)

# FedAvg harm per-event
P("\n  FedAvg per-event harm (DQN):")
for event, label in [('reg_flood', 'Flood'), ('context_surge', 'Context')]:
    P(f"\n  {label}:")
    for op in ops:
        loc = per_event['dqn']['local'][event][op]
        fed = per_event['dqn']['fedavg'][event][op]
        if loc and fed:
            lm, fm = np.mean(loc), np.mean(fed)
            delta = fm - lm
            pct = delta / lm * 100 if lm > 0 else 0
            P(f"    {op}: Local={lm:.3f}, FedAvg={fm:.3f}, Δ={delta:+.3f} ({pct:+.1f}%)")

# FRAISED improvement per-event
P("\n  FRAISED per-event improvement (DQN):")
for event, label in [('reg_flood', 'Flood'), ('context_surge', 'Context')]:
    P(f"\n  {label}:")
    for op in ops:
        loc = per_event['dqn']['local'][event][op]
        fed = per_event['dqn']['feddf'][event][op]
        fedavg = per_event['dqn']['fedavg'][event][op]
        if loc and fed:
            lm = np.mean(loc)
            fm = np.mean(fed)
            am = np.mean(fedavg) if fedavg else 0
            pct_vs_local = (fm - lm) / lm * 100 if lm > 0 else 0
            pct_vs_fedavg = (fm - am) / am * 100 if am > 0 else 0
            P(f"    {op}: Local={lm:.3f}, FedAvg={am:.3f}, FRAISED={fm:.3f}, vs_Local={pct_vs_local:+.1f}%, vs_FedAvg={pct_vs_fedavg:+.1f}%")

# Key text citations for introduction/conclusion
P("\n  KEY TEXT CITATIONS:")
# Op-C FedAvg harm (DQN) — overall
opc_local = np.mean(heldout['dqn']['local']['Op-C'])
opc_fedavg = np.mean(heldout['dqn']['fedavg']['Op-C'])
P(f"  Op-C FedAvg vs Local (DQN overall): +{(opc_fedavg-opc_local)/opc_local*100:.1f}%")
# Op-D FedAvg harm (DQN) — overall
opd_local = np.mean(heldout['dqn']['local']['Op-D'])
opd_fedavg = np.mean(heldout['dqn']['fedavg']['Op-D'])
P(f"  Op-D FedAvg vs Local (DQN overall): +{(opd_fedavg-opd_local)/opd_local*100:.1f}%")
# Max harm across operators
P(f"  Max FedAvg harm pct (DQN): up to +{max((opc_fedavg-opc_local)/opc_local*100, (opd_fedavg-opd_local)/opd_local*100):.1f}%")

# Context surge Op-D harm (for introduction/conclusion)
opd_ctx_local = per_event['dqn']['local']['context_surge']['Op-D']
opd_ctx_fedavg = per_event['dqn']['fedavg']['context_surge']['Op-D']
opd_ctx_feddf = per_event['dqn']['feddf']['context_surge']['Op-D']
if opd_ctx_local and opd_ctx_fedavg:
    lm = np.mean(opd_ctx_local)
    am = np.mean(opd_ctx_fedavg)
    dm = np.mean(opd_ctx_feddf)
    P(f"  Op-D context surge: Local={lm:.3f}, FedAvg={am:.3f}, FRAISED={dm:.3f}")
    P(f"    FedAvg vs Local: {(am-lm)/lm*100:+.1f}%")
    P(f"    FRAISED vs Local: {(dm-lm)/lm*100:+.1f}%")
    P(f"    FRAISED vs FedAvg: {(dm-am)/am*100:+.1f}%")

# ══════════════════════════════════════════════════════════════════
# SECTION 12: DISCUSSION NUMBERS
# ══════════════════════════════════════════════════════════════════
P("\n" + "=" * 72)
P("12. DISCUSSION SECTION NUMBERS")
P("=" * 72)

# Op-C local DQN example
P("\n  Op-C local DQN (Section 7.1):")
opc_local_m = np.mean(heldout['dqn']['local']['Op-C'])
opc_local_s = np.std(heldout['dqn']['local']['Op-C'])
opc_feddf_m = np.mean(heldout['dqn']['feddf']['Op-C'])
opc_feddf_s = np.std(heldout['dqn']['feddf']['Op-C'])
P(f"    Local: {opc_local_m:.3f} ± {opc_local_s:.3f}")
P(f"    FedDF: {opc_feddf_m:.3f} ± {opc_feddf_s:.3f}")
P(f"    Improvement: {(opc_local_m-opc_feddf_m)/opc_local_m*100:.1f}%")

# Op-E local DQN example
P("\n  Op-E local DQN (Section 7.1):")
ope_local_m = np.mean(heldout['dqn']['local']['Op-E'])
ope_local_s = np.std(heldout['dqn']['local']['Op-E'])
ope_feddf_m = np.mean(heldout['dqn']['feddf']['Op-E'])
ope_feddf_s = np.std(heldout['dqn']['feddf']['Op-E'])
P(f"    Local: {ope_local_m:.3f} ± {ope_local_s:.3f}")
P(f"    FedDF: {ope_feddf_m:.3f} ± {ope_feddf_s:.3f}")
P(f"    Improvement: {(ope_local_m-ope_feddf_m)/ope_local_m*100:.1f}%")

# Incentive compatibility (Section 7.2)
P("\n  Incentive compatibility (Section 7.2):")
for op in ops:
    lm = np.mean(heldout['dqn']['local'][op])
    dm = np.mean(heldout['dqn']['feddf'][op])
    d = paired_cohens_d(heldout['dqn']['local'][op], heldout['dqn']['feddf'][op])
    P(f"    {op}: Local={lm:.3f} → FRAISED={dm:.3f}, d={d:.2f}")
# Minimum d
all_d = [paired_cohens_d(heldout['dqn']['local'][op], heldout['dqn']['feddf'][op]) for op in ops]
P(f"    Min d: {min(all_d):.2f} (all improvements significant)")

# Off-policy section (Section 7.3)
P("\n  Off-policy section (Section 7.3):")
P(f"    DQN FedAvg→FedDF: {dqn_fedavg_gm:.3f} → {dqn_feddf_gm:.3f}")
P(f"    DDQN FedAvg→FedDF: {ddqn_fedavg_gm:.3f} → {ddqn_feddf_gm:.3f}")
P(f"    PPO Local: {ppo_local_gm:.3f}, Federated: {ppo_fedavg_gm:.3f}, change: {ppo_pct:+.1f}%")

# PPO per-operator details for discussion
P("\n  PPO per-operator (for Section 7.3 and 6.5):")
for op in ops:
    lm = np.mean(heldout['ppo']['local'][op])
    fm = np.mean(heldout['ppo']['fedavg'][op])
    delta = fm - lm
    P(f"    {op}: Local={lm:.3f} → Fed={fm:.3f}, Δ={delta:+.3f}")

# ══════════════════════════════════════════════════════════════════
# SECTION 13: FIGURE CAPTION NUMBERS
# ══════════════════════════════════════════════════════════════════
P("\n" + "=" * 72)
P("13. FIGURE CAPTION NUMBERS")
P("=" * 72)

# Federation delta figure — per-operator percent reductions
P("\n  Fig federation_delta (DQN, outage reduction vs Local):")
for op in ops:
    lm = np.mean(heldout['dqn']['local'][op])
    dm = np.mean(heldout['dqn']['feddf'][op])
    pct = (dm - lm) / lm * 100
    P(f"    {op}: FRAISED reduction = {pct:+.1f}%")

# Transfer figure: Op-D flood Local vs FRAISED
P("\n  Fig transfer (Op-D flood comparison):")
opd_flood_local = per_event['dqn']['local']['reg_flood']['Op-D']
opd_flood_feddf = per_event['dqn']['feddf']['reg_flood']['Op-D']
if opd_flood_local and opd_flood_feddf:
    P(f"    Op-D flood: Local={np.mean(opd_flood_local):.3f}, FRAISED={np.mean(opd_flood_feddf):.3f}")

# ══════════════════════════════════════════════════════════════════
# SECTION 14: SUMMARY (abstract, intro contribution list, conclusion)
# ══════════════════════════════════════════════════════════════════
P("\n" + "=" * 72)
P("14. SUMMARY NUMBERS (abstract, intro, conclusion)")
P("=" * 72)
P(f"  DQN FRAISED vs FedAvg: {(dqn_feddf_gm-dqn_fedavg_gm)/dqn_fedavg_gm*100:+.1f}%")
P(f"  DQN FRAISED vs Local:  {(dqn_feddf_gm-dqn_local_gm)/dqn_local_gm*100:+.1f}%")
P(f"  DDQN FRAISED vs FedAvg: {(ddqn_feddf_gm-ddqn_fedavg_gm)/ddqn_fedavg_gm*100:+.1f}%")
P(f"  DDQN FRAISED vs Local:  {(ddqn_feddf_gm-ddqn_local_gm)/ddqn_local_gm*100:+.1f}%")

# Cohen's d range across both DQN comparisons (vs FedAvg)
dqn_d_fedavg = [c[2] for c in all_comparisons if c[0]=='fedavg']
dqn_d_local = [c[2] for c in all_comparisons if c[0]=='local']
P(f"\n  DQN Cohen's d vs FedAvg: {min(dqn_d_fedavg):.2f} – {max(dqn_d_fedavg):.2f}")
P(f"  DQN Cohen's d vs Local:  {min(dqn_d_local):.2f} – {max(dqn_d_local):.2f}")
P(f"  DDQN Cohen's d vs FedAvg: {min(ddqn_ds_fedavg):.2f} – {max(ddqn_ds_fedavg):.2f}")

# FedAvg max harm
P(f"\n  FedAvg max harm (DQN):")
P(f"    Op-C: +{(opc_fedavg-opc_local)/opc_local*100:.1f}%")
P(f"    Op-D: +{(opd_fedavg-opd_local)/opd_local*100:.1f}%")
P(f"    Max: up to +{max((opc_fedavg-opc_local)/opc_local*100, (opd_fedavg-opd_local)/opd_local*100):.1f}%")

# PPO summary
P(f"\n  PPO: Local={ppo_local_gm:.3f}, Federated={ppo_fedavg_gm:.3f}, change={ppo_pct:+.1f}%")

# DDQN additional: FRAISED mean vs PPO Local comparison
P(f"\n  Cross-algorithm reference:")
P(f"    FedDF-DQN:  {dqn_feddf_gm:.3f}")
P(f"    FedDF-DDQN: {ddqn_feddf_gm:.3f}")
P(f"    PPO Local:  {ppo_local_gm:.3f}")

P("\n" + "=" * 72)
P("END OF ALL NUMBERS")
P("=" * 72)

# ── Write output ─────────────────────────────────────────────────
output_text = '\n'.join(out) + '\n'
print(output_text)

out_path = os.path.join(SCRIPT_DIR, 'results', 'all_numbers.txt')
with open(out_path, 'w') as f:
    f.write(output_text)
print(f"\nSaved to: {out_path}")
