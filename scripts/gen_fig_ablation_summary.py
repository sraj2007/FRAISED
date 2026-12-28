import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.family": "Liberation Sans",
                     "pdf.fonttype": 42, "ps.fonttype": 42, "font.size": 7})
# values and SDs from Table tab:ablation_results (DQN, 10 seeds)
groups = [
 ("Structural", [("FRAISED (full)", 0.137, 0.007, "base"),
                 ("FedAvg replacement", 0.228, 0.005, "bad"),
                 ("Single-client teacher", 0.166, 0.021, "oth"),
                 ("Random proxy states", 0.135, 0.021, "oth")]),
 ("Temperature", [(r"$\tau=0.5$", 0.144, 0.012, "oth"),
                  (r"$\tau=1.0$", 0.137, 0.009, "oth"),
                  (r"$\tau=5.0$", 0.135, 0.004, "oth")]),
 ("Proxy-set size", [(r"$n=100$", 0.142, 0.013, "oth"),
                     (r"$n=250$", 0.132, 0.007, "oth"),
                     (r"$n=1{,}000$", 0.145, 0.010, "oth")]),
]
COL = {"base": "#007A5A", "bad": "#D55E00", "oth": "#6C93B8"}   # colour-blind-safe
BASE = 0.137

fig, ax = plt.subplots(figsize=(3.5, 3.5))
y, ticks, labels, heads, seps = 0, [], [], [], []
for gi, (g, rows) in enumerate(groups):
    if gi: y += 0.5; seps.append(y - 0.25)
    heads.append((y, g)); y += 1
    for name, m, s, c in rows:
        ax.barh(y, m, height=0.68, color=COL[c], zorder=3)
        ax.errorbar(m, y, xerr=s, fmt="none", ecolor="#222222", elinewidth=0.8, capsize=2, capthick=0.8, zorder=4)
        ax.text(m + s + 0.004, y, f"{m:.3f}", va="center", ha="left", fontsize=6.8, zorder=5)
        ticks.append(y); labels.append(name); y += 1
ax.axvline(BASE, color="#007A5A", ls="--", lw=0.9, zorder=2)
ax.text(BASE + 0.004, heads[0][0], "dashed: full FRAISED\n(0.137)", color="#007A5A", fontsize=7,
        ha="left", va="center", style="italic", linespacing=1.1)
for yy, g in heads:
    ax.text(-0.012, yy, g, transform=ax.get_yaxis_transform(), ha="right", va="center",
            fontsize=7, fontweight="bold", color="#333333", clip_on=False)
ax.set_yticks(ticks); ax.set_yticklabels(labels, fontsize=7)
ax.tick_params(axis="y", length=0, pad=3)
ax.set_ylim(y - 0.3, -0.7); ax.set_xlim(0, 0.275)
ax.set_xticks([0, 0.05, 0.10, 0.15, 0.20, 0.25])
ax.set_xlabel("Mean outage rate (across all operators)", fontsize=7.2)
ax.tick_params(axis="x", labelsize=6.8)
ax.xaxis.grid(True, color="#DDDDDD", lw=0.5, zorder=0); ax.set_axisbelow(True)
for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
fig.text(0.99, 0.005, "DQN, 10 seeds, 50 rounds; error bars: \u00b11 SD", ha="right", va="bottom",
         fontsize=7, color="#555555", style="italic")
fig.subplots_adjust(left=0.40, right=0.98, top=0.985, bottom=0.14)
fig.savefig("figures/fig_ablation_summary.pdf")
print("Done: figures/fig_ablation_summary.pdf")
