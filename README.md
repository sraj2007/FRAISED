# FRAISED - Supplementary Material

**Federated Reinforcement Learning for AMF Instance Scaling via Ensemble Distillation (FRAISED)**

Supplementary artifacts for the paper:
*"Federated Reinforcement Learning with Ensemble Distillation for Heterogeneous AMF Degradation Mitigation in 5G Core Networks"*

---

## Description

This package contains the complete source code, configuration files, experiment scripts, pre-generated figures, and summary results for reproducing all experiments and figures reported in the paper. The FRAISED simulator implements a federated reinforcement learning framework for adaptive AMF (Access and Mobility Management Function) instance scaling in heterogeneous 5G core network environments.

## Size

Compressed package: ~2.3 MB. Raw experiment results (not included): ~980 MB.

## Platform

- Operating System: Linux (tested on Ubuntu 22.04 LTS under WSL2)
- Hardware: CUDA-capable GPU recommended; CPU training is possible but significantly slower
- Python: 3.10 or higher

## Environment

- torch >= 2.0 (tested with 2.14.1+cu126)
- numpy >= 2.0 (tested with 2.5.4)
- matplotlib >= 3.8 (tested with 3.11.2)
- scipy >= 1.10 (tested with 1.18.1)
- gymnasium >= 1.0 (tested with 1.4.0)
- flwr >= 1.0 (tested with 1.43.0)
- pyyaml >= 6.0 (tested with 6.0.3)

Full dependency list is provided in `requirements.txt`.

---

## Major Component Description

```
FRAISED_Artifacts/
├── README.md                        # This file
├── requirements.txt                 # Python dependencies
├── experiment_manifest.csv          # Full list of experiments
├── raw_result_checksums.txt         # SHA-256 of every raw campaign output file
├── config/
│   └── operators.yaml               # Operator configurations (5 heterogeneous operators)
├── src/                             # Simulator source code
│   ├── agents/                      # RL agents (DQN, DDQN, PPO, threshold baseline)
│   ├── amf_model/                   # M/M/v queueing model for AMF instances
│   ├── env/                         # Gymnasium environment, demand model, event injection
│   ├── eval/                        # Stress-test evaluation harness
│   ├── federation/                  # Federated learning (FedAvg, FedProx, FRAISED)
│   └── stats/                       # Statistical analysis (bootstrap CI, Holm correction)
├── scripts/
│   ├── run_campaign.py              # Main experiment campaign launcher
│   ├── run_ablation.py              # Ablation study launcher
│   ├── compute_all_numbers.py       # Recompute all paper statistics from raw results
│   ├── extract_per_event.py         # Extract per-event-type metrics
│   ├── generate_plots.py            # Main figures (outage curves, federation delta, transfer)
│   ├── gen_fig5_fig6.py             # Figures 5 and 6 (CDF and box plots)
│   ├── gen_fig8_ablation.py         # Figure 8 (ablation bar chart)
│   └── gen_fig_ablation_summary.py  # Ablation summary figure (horizontal layout)
├── results/
│   ├── campaign_summary.csv         # Aggregate results (all algorithms x methods x operators)
│   └── campaign_per_event.csv       # Per-event-type breakdown
└── figures/                         # Pre-generated PDF figures
```

**Note:** Raw experiment results (~980 MB) are not included due to size constraints.
The summary CSVs contain all values needed to reproduce every table and figure in the paper.
SHA-256 checksums of every raw result file are provided in `raw_result_checksums.txt`
so that re-runs can be verified against the original outputs.

---

## Detailed Setup Instructions

```bash
# 1. Extract the package
unzip FRAISED_Artifacts.zip
cd FRAISED_Artifacts

# 2. Create and activate virtual environment
python -m venv .venv
source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Install Liberation Sans font (required for figures)
sudo apt-get install fonts-liberation
rm -rf ~/.cache/matplotlib
```

---

## Detailed Run Instructions

### Full Experiment Campaign

```bash
python scripts/run_campaign.py --output-dir results/campaign
```

This runs all combinations of:
- Algorithms: DQN, DDQN, PPO
- Federation methods: Local, FedAvg, FedProx (mu_p=0.1), FRAISED
- Operators: Op-A through Op-E (5 heterogeneous operators)
- Seeds: 0-9 (10 independent seeds)

Configuration: 50 federation rounds x 25 local episodes x 96 steps/episode = 120,000 steps per operator.

Evaluation: 50 held-out stress-test episodes per seed, using STRESS_SEED_BASE=4,000,000 and HELDOUT_SEED_BASE=6,000,000.

Expected runtime: Several days on a single GPU. All scripts support resumable execution with per-seed fault tolerance:

```bash
python scripts/run_campaign.py --output-dir results/campaign --resume
```

### Ablation Study

```bash
python scripts/run_ablation.py --output-dir results/ablation
```

Runs the FRAISED ablation variants (no-distillation, no-synthetic-states, reduced-ensemble, etc.) for DQN only.

```bash
python scripts/run_ablation.py --output-dir results/ablation --resume
```

### Regenerating Figures

All plotting scripts read from the summary CSVs in `results/`:

```bash
# Main outage-rate learning curves, federation delta, and per-event transfer
python scripts/generate_plots.py

# CDF and box-plot figures (Figures 5-6)
python scripts/gen_fig5_fig6.py

# Ablation bar chart (Figure 8)
python scripts/gen_fig8_ablation.py

# Ablation summary (horizontal layout)
python scripts/gen_fig_ablation_summary.py
```

Output PDFs are saved to `figures/`.

### Recomputing Statistics

```bash
# Recompute all numbers reported in the paper
python scripts/compute_all_numbers.py

# Extract per-event-type metrics
python scripts/extract_per_event.py
```

These scripts reproduce every statistic in the paper from the raw campaign results, including outage rates (mean +/- SD over 10 seeds, population SD with divisor n), bootstrap 95% confidence intervals (percentile method, B=10,000), Wilcoxon signed-rank tests with Holm-Bonferroni correction, effect sizes (paired d_z), and per-event transfer analysis.

---

## Output Description

### Experiment Outputs

Each experiment run produces a `results.json` file containing:
- Outage rates per evaluation episode
- Per-event-type outage breakdowns
- Training return histories
- Model checkpoints

### Summary CSVs

- `campaign_summary.csv`: Aggregate outage rates for all algorithm x method x operator combinations (mean, SD, CI over 10 seeds)
- `campaign_per_event.csv`: Per-event-type outage rate breakdown

### Figures

| Figure | File | Description |
|--------|------|-------------|
| Fig. 1 | fig_system_model.pdf | System architecture |
| Fig. 2 | fig_connected_ues_15days.pdf | 15-day connected UE demand pattern |
| Fig. 3 | fig_opc_opd_contrast.pdf | CPU/memory utilization contrast |
| Fig. 4 | fig_training_return_dqn.pdf | DQN training return curves |
| Fig. 5 | fig_federation_delta_dqn.pdf | Federation delta (outage reduction) |
| Fig. 6 | fig_transfer_flood_context_dqn.pdf | Per-event knowledge transfer |
| Fig. 7 | fig_training_return_ppo.pdf | PPO training return curves |
| Fig. 8 | fig_ablation_summary.pdf | Ablation study summary |
| Fig. 9 | fig_aggregation_comparison.pdf | Aggregation method comparison |

---

## Operator Configurations

| Operator | Profile | Subscribers | Base Instances | Event Types |
|----------|---------|-------------|----------------|-------------|
| Op-A | National | 300,000 | 3 | Registration flood, handover storm |
| Op-B | Urban mobile | 200,000 | 2 | Latency surge, handover storm |
| Op-C | IoT / mMTC | 250,000 | 2 | UE context burst, instance failure |
| Op-D | Industrial / URLLC | 180,000 | 2 | Latency surge, instance failure |
| Op-E | Rural | 120,000 | 2 | Registration flood, UE context burst |

Full configurations are in `config/operators.yaml`.

---

## Key Simulation Parameters

| Parameter | Value |
|-----------|-------|
| Queueing model | M/M/v (v=8 servers per instance) |
| Degradation threshold kappa | 0.40 |
| Degradation rate vartheta | N(0.72, 0.03^2) |
| EWMA anomaly detector alpha | 0.1 (warmup = 8) |
| Discount factor gamma | 0.99 |
| Peak busy-hour load | 180 (experiments) |
| FedProx proximal mu_p | 0.1 |

---

## Contact Information

- Silvio R. Araujo Jr. — silvioromero@fei.edu.br
- Reinaldo A. C. Bianchi — rbianchi@fei.edu.br

Centro Universitario FEI, Sao Bernardo do Campo, Brazil
