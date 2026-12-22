# Inventory Management using Reinforcement Learning

A custom Gymnasium environment for multi-product inventory management, evaluated using Random, Fixed Reorder, and PPO policies.

## 1. Problem Description

The environment simulates a continuously operating business managing three products over 30-day simulation episodes.

The agent makes daily replenishment decisions while considering inventory levels, pending deliveries, stochastic customer demand, supplier capacity, and economic costs.

## 2. Environment Design

| Parameter | Value |
|---|---|
| Products | 3 |
| Demand model | Poisson |
| Daily demand rates | [5, 8, 3] |
| Lead time | 2 days |
| Initial inventory | [10, 10, 10] |
| Maximum order quantities | [5, 10, 5] |
| Episode horizon | 30 days |

### Observation Space

A 10-dimensional observation containing:
- Current inventory of three products.
- Orders arriving tomorrow.
- Orders arriving after tomorrow.
- Remaining simulation days.

### Action Space

`MultiBinary(3)`

Each action element determines whether to place a replenishment order for one product.

## 3. Reward Design

The economic reward is calculated as:

`Revenue - Purchase Cost - Holding Cost - Stockout Penalty`

The environment also exposes reward components through the `info` dictionary.

## 4. Project Structure

```text
inventory-management-rl/
├── src/
│   └── inventory_rl/
│       ├── __init__.py
│       ├── environment.py
│       ├── policies.py
│       └── wrappers.py
├── tests/
├── experiments/
├── artifacts/
├── reports/
│   ├── figures/
│   └── results/
├── pyproject.toml
└── README.md
```

## 5. Installation

Python 3.11 is recommended.

```bash
python -m pip install -e ".[train,test]"
```

## 6. Running Tests

```bash
python -m pytest tests --cov=inventory_rl --cov-report=term-missing --cov-fail-under=80
```

## 7. Running Experiments

```bash
python experiments/run_experiments.py
```

The experiment pipeline trains five independent PPO seeds for each reward configuration, evaluates Random and Fixed baselines, and generates statistical summaries and figures.

## 8. Experimental Configuration

- Algorithm: Proximal Policy Optimization (PPO).
- Framework: Stable-Baselines3.
- Training seeds: 42, 43, 44, 45, 46.
- Training budget: 50,000 requested timesteps per model.
- Actual rollout-aligned budget: 50,176 timesteps per model.
- Evaluation seeds: 200–229.
- Observation normalization: VecNormalize.
- Reward normalization: VecNormalize during training.
- Evaluation uses raw economic rewards.

## 9. Experimental Results

| Policy | Mean Episode Reward |
|---|---:|
| Random | 1810.63 |
| Fixed Reorder | 3370.80 |
| PPO - Unshaped | 3683.65 |
| PPO - Shaped | 3681.25 |

Unshaped PPO achieved approximately 9.28% higher mean reward than the Fixed Reorder baseline.

Shaped PPO achieved approximately 9.21% higher mean reward than the Fixed Reorder baseline.

### Paired Scenario Comparisons

| Comparison | Mean Difference | 95% CI |
|---|---:|---:|
| Unshaped PPO - Fixed | 312.85 | [241.18, 384.53] |
| Shaped PPO - Fixed | 310.45 | [235.90, 384.99] |
| Unshaped PPO - Random | 1873.02 | [1717.74, 2028.30] |
| Shaped PPO - Unshaped PPO | -2.41 | [-12.32, 7.50] |

### Training-Seed-Level Comparisons

The following differences use five independent PPO training seeds, with paired evaluation across the same 30 scenarios.

| Comparison | Mean Difference | 95% CI |
|---|---:|---:|
| Unshaped PPO - Fixed | 312.85 | [214.23, 411.47] |
| Unshaped PPO - Random | 1873.02 | [1774.40, 1971.64] |
| Shaped PPO - Fixed | 310.45 | [208.19, 412.70] |
| Shaped PPO - Random | 1870.61 | [1768.36, 1972.87] |
| Shaped PPO - Unshaped PPO | -2.41 | [-9.55, 4.74] |

### Reward Shaping Ablation

Both reward configurations reached the Fixed Policy mean reward threshold at the first reported 10,000-timestep evaluation checkpoint in all five runs.

No measurable learning-speed improvement from the tested reward-shaping configuration was observed.

## 10. Generated Outputs

- `reports/results/episode_returns.csv`
- `reports/results/summary.csv`
- `reports/results/reward_shaping_ablation.csv`
- `reports/results/paired_comparison.csv`
- `reports/results/training_seed_paired_comparison.csv`
- `reports/figures/learning_curves.png`
- `reports/figures/policy_comparison.png`

Trained models are stored locally under `artifacts/models/` and excluded from Git by default.

## 11. Limitations

- The environment represents a simplified inventory management system.
- Results depend on the selected demand, pricing, cost, supplier, and lead-time parameters.
- Five training seeds provide an initial estimate of PPO training variability.
- Reward shaping did not demonstrate an advantage under the tested configuration and training budget.
- Real-world factors such as supplier disruptions, changing prices, and correlated demand are not fully modeled.

## 12. Reproducibility

The environment uses Gymnasium seeding, and the experiment pipeline records training and evaluation seeds.

Install the dependencies and execute the test and experiment commands above to reproduce the project.

## Training-seed-level paired comparisons

Each PPO model was evaluated on the same 30 evaluation scenarios.
Paired differences were calculated separately for each of five
independent training seeds. Confidence intervals use Student's
t-distribution with 4 degrees of freedom.

| Comparison | Mean Difference | 95% CI |
|---|---:|---:|
| Unshaped PPO - Fixed | 312.85 | [214.23, 411.47] |
| Unshaped PPO - Random | 1873.02 | [1774.40, 1971.64] |
| Shaped PPO - Fixed | 310.45 | [208.19, 412.70] |
| Shaped PPO - Random | 1870.61 | [1768.36, 1972.87] |
| Shaped PPO - Unshaped PPO | -2.41 | [-9.55, 4.74] |

The results show that both PPO configurations outperform the
baseline policies in the tested scenarios. No clear performance
difference was observed between shaped and unshaped PPO.
