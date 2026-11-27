# Multi-Objective Hyperparameter Optimization for Edge AI Deployment

> **Course:** Nhập môn Tối ưu hóa (Introduction to Optimization) — Van Lang University, Faculty of IT (AI Major)  
> **Author:** Thương Gia Khanh (MSSV: `2474802015105`)

## 1. Problem Statement
Deploying tree-ensemble models (such as Random Forest) on resource-constrained Edge devices faces a direct trade-off between **predictive performance** and **computational complexity** (memory footprint and inference latency). Default configurations often produce overly deep, bloated forests with thousands of nodes that waste RAM and slow down inference without improving generalization.

This project formulates Random Forest tuning on the **UCI Breast Cancer Wisconsin (Diagnostic)** benchmark as a **Multi-Objective Optimization (MOO)** problem, comparing a Default Baseline, Random Search, and a Multi-Objective Evolutionary Algorithm (**Pareto-GA**) under an identical evaluation budget.

## 2. Optimization Formulation
- **Decision Variables** $x = (n\_estimators, max\_depth, min\_samples\_split, min\_samples\_leaf, max\_features)$
- **Objectives:**
  - Maximize $f_1(x) = \text{Validation F1-score}$
  - Minimize $f_2(x) = \text{Total Tree Nodes (Model Complexity)}$
- **Edge Deployment Constraints:**
  - $g_1(x): \text{Total Nodes} \le 500$
  - $g_2(x): \text{Validation F1-score} \ge 0.95$

## 3. Dataset & Experimental Protocol
- **Dataset:** UCI Breast Cancer Wisconsin (569 samples, 30 features, binary classification).
- **Split:** Stratified 60% Train (341) / 20% Validation (114) / 20% Held-out Test (114), `random_state=42`.
- **Fairness & Anti-Leakage:** All optimizers share the exact same **40-trial evaluation budget per seed** across **5 random seeds** (`10, 20, 30, 40, 50`). The held-out Test set is evaluated **strictly once** after final configuration selection.

## 4. Key Results

### Method Comparison (5 Seeds × 40 Trials = 200 Evaluations/Method)
| Method | Best Val F1 (Mean ± SD) | Hypervolume (Mean ± SD) | Edge Feasibility Rate | Avg Search Time |
| :--- | :---: | :---: | :---: | :---: |
| **Baseline (Default RF)** | `0.9650` (1 run) | — | 0.0% (2,716 nodes) | — |
| **Random Search** | `0.9650 ± 0.0000` | `0.1127 ± 0.0005` | 40.5% | 6.11 s |
| **Pareto-GA (Ours)** | **`0.9666 ± 0.0027`** | **`0.1145 ± 0.0022`** | **64.5%** | **3.39 s** |

### Final Held-Out Test Set Evaluation (One-Time Evaluation)
| Configuration | Test Accuracy | Test F1-score | Total Nodes | Inference Latency (114 samples) | Reduction vs. Baseline |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Baseline (Default RF)** | 95.61% | 0.9655 | 3,556 | 8.20 ms | — |
| **P2: Selected Edge ★** | **95.61%** | **0.9664** | **59** | **0.64 ms** | **-98.3% nodes, 12.8× faster** |
| **P3: Selected Server** | 95.61% | 0.9655 | 1,250 | 2.95 ms | -64.8% nodes, 2.8× faster |

![Pareto Front](figures/fig2_pareto_front.png)
![Convergence Curve](figures/fig1_convergence.png)

## 5. How to Run
```bash
# 1. Clone repository
git clone https://github.com/<your-username>/optimization-rf-edge-pareto.git
cd optimization-rf-edge-pareto

# 2. Install dependencies (Python >= 3.10)
pip install -r requirements.txt

# 3. Run full experiment & regenerate logs
python src/run_experiment.py
```

## 6. Repository Structure
```text
optimization-rf-edge-pareto/
├── README.md
├── requirements.txt
├── .gitignore
├── src/
│   └── run_experiment.py      # End-to-end reproducible optimization script
├── results/
│   ├── trials_log.csv         # Complete log of 400 evaluations (2 methods × 5 seeds × 40 trials)
│   ├── pareto_solutions.csv   # Non-dominated Pareto-optimal configurations
│   └── summary_metrics.json   # Summary statistics & held-out test metrics
├── figures/
│   ├── fig1_convergence.png
│   ├── fig2_pareto_front.png
│   ├── fig3_latency_tradeoff.png
│   └── fig4_stability_seeds.png
├── report/                    # Final Word/PDF report
└── data/
    └── README.md              # Dataset provenance & citation
```

## 7. Limitations & Future Work
- Breast Cancer Wisconsin is a small tabular dataset (569 samples); latency gains should be further validated on larger datasets and actual ARM/Edge hardware (e.g., Raspberry Pi).
- Future extensions include comparing against NSGA-II / Optuna MOTPE and adding explicit flash memory (KB) measurement.

## 8. AI Assistance
AI tools (Gemini) were used to assist with code structuring, documentation drafting, and visualization formatting. All optimization formulations, experimental runs, numerical logs, and final model selection decisions were independently executed and verified by the author.
