<h1 align="center">🖨️ Press &amp; RIP Anomaly + Bottleneck Forecaster</h1>

<p align="center">
  Residual-based anomaly detection and queue-delay forecasting that links <b>prepress / RIP (DFE)</b> workload with <b>industrial press telemetry</b>.
</p>

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white">
  <img alt="scikit-learn" src="https://img.shields.io/badge/scikit--learn-1.3%2B-F7931E?logo=scikitlearn&logoColor=white">
  <img alt="pandas" src="https://img.shields.io/badge/pandas-2.0%2B-150458?logo=pandas&logoColor=white">
  <img alt="Data" src="https://img.shields.io/badge/data-synthetic-lightgrey">
  <img alt="F1" src="https://img.shields.io/badge/F1-0.90-brightgreen">
</p>

---

## 📌 Table of Contents
- [Problem](#-problem)
- [How it works](#-how-it-works)
- [Dataset](#-dataset)
- [Results](#-results)
- [Quick start](#-quick-start)
- [Optional external evaluation](#-optional-external-evaluation)
- [Project structure](#-project-structure)
- [Outputs](#-outputs)
- [Limitations](#-limitations)
- [Future work](#-future-work)

## 🎯 Problem
In digital printing, throughput and quality problems come from two linked places: the **RIP/DFE** that processes the job, and the **press** that prints it. A slow RIP starves the press and builds a queue; a clogged printhead or colour drift ruins output.

Plain threshold alarms fail here because pressures, delta E and RIP time all shift *normally* with job content (ink coverage, page count, substrate, ink temperature). This project separates **normal workload-driven variation** from **real faults**, then turns each alert into an **operator action**.

## ⚙️ How it works

```mermaid
flowchart LR
    A[Job features<br/>pages, complexity, TAC,<br/>substrate, ink] --> B[Ridge baselines<br/>trained on healthy jobs 0-399]
    B --> C[Residuals<br/>actual - predicted]
    C --> D[Standardize + PCA 3<br/>Hotelling T² and Q]
    C --> E[Isolation Forest]
    A --> F[Gradient Boosting<br/>queue-delay forecast]
    D --> G[Decision engine]
    E --> G
    F --> G
    G --> H[Recommendation<br/>ICC / nozzle purge /<br/>batch split / speed cap]
```

| Step | Method | Purpose |
|---|---|---|
| 1. Baseline | Ridge + `ColumnTransformer` + `OneHotEncoder` | Predict expected `p_c`, `p_m`, `p_y`, `p_k`, `delta_e`, `rip_time` from the job |
| 2. Residuals | actual − predicted | Remove normal operating shifts |
| 3. Multivariate detection | StandardScaler → PCA(3) → **T²** and **Q (SPE)**, 99th-percentile healthy limits | Catch combined and structure-breaking deviations |
| 4. Non-linear check | Isolation Forest (`contamination=0.05`) | Catch isolated outliers |
| 5. Bottleneck forecast | `GradientBoostingRegressor` | Predict `queue_delay`; large gap = bottleneck |
| 6. Decision engine | Rules on residuals, queue gap, substrate, high-ink flag (≥ 75th pct) | Actionable recommendation |

> Every model is fitted **only on the healthy window (jobs 0–399)**, so faults can't leak into the baseline.

### Recommended actions
| Signal | Action |
|---|---|
| Strong channel-pressure residual (e.g. `p_m_res`) | Nozzle check and purge on that channel |
| `delta_e_res` high | ICC recalibration / re-profiling (review TAC cap for high-ink jobs) |
| `rip_time_res` high | Batch splitting / pre-RIP |
| Queue delay far above forecast | Speed capping / rescheduling |

A strongly deviating channel pressure is treated as the **root cause** ahead of delta E, because a failing nozzle also raises delta E.

## 🗂️ Dataset
Synthetic, **1,500 sequential jobs** (`press_rip_telemetry.csv`).

| Group | Columns |
|---|---|
| Prepress / RIP | `pages`, `complexity`, `tac`, `substrate_type` (coated, uncoated, label_film), `est_ink_ml` |
| Press telemetry | `press_speed`, `ink_temp`, `p_c`, `p_m`, `p_y`, `p_k`, `nozzle_health`, `delta_e` |
| Timing | `rip_time`, `print_time`, `queue_delay` |
| Label | `true_fault` |

| Window | Jobs | Condition |
|---|---|---|
| Healthy baseline (training) | 0 – 399 | normal |
| RIP bottleneck | 450 – 539 | `rip_time` multiplied |
| Magenta head fault | 850 – 959 | `p_m` up, nozzle health down |
| Delta E drift | 1220 – 1359 | gradual delta E rise |

## 📊 Results
Evaluated on the test window (**jobs 400–1499**, 1,100 jobs, 340 of them faulty).

| Alarm | Precision | Recall | F1 |
|---|---|---|---|
| **Combined (T² ∪ Q ∪ IF)** | **0.859** | **0.950** | **0.902** |
| Hotelling T² | 0.965 | 0.891 | 0.927 |
| Q residual | 0.963 | 0.921 | 0.941 |
| Isolation Forest | 0.817 | 0.682 | 0.744 |

| Fault | Recall |
|---|---|
| RIP bottleneck | 100% |
| Magenta head fault | 100% |
| Delta E drift | 87.9% (gradual onset hides the first jobs) |

False-alarm rate on healthy test jobs is about **7%**. Queue-forecast mean absolute error is about **2.5 s** on normal jobs and **13.3 s** during faults.

![Monitoring report](results/press_rip_report.png)
*Top to bottom: Hotelling T², Q residual, and actual vs forecast queue delay. Shaded bands are the injected faults.*

![Recommended actions](results/press_rip_actions.png)
*Recommended action category for each true fault type.*

> ⚠️ These numbers come from **synthetic data** generated alongside the detectors. They demonstrate the method, not real-press performance.

## 🚀 Quick start
```bash
git clone https://github.com/<your-username>/press-rip-anomaly-forecaster.git
cd press-rip-anomaly-forecaster
pip install -r requirements.txt
python press_rip_forecaster.py
```
Then open `results/dashboard.html` in a browser.

Options:
```bash
python press_rip_forecaster.py --data-dir data --out-dir results --seed 42
```

## 🔌 Optional external evaluation
Place these files in `data/` (exact names) and re-run:

| File | What is evaluated |
|---|---|
| `synthetic_data.csv` | Delta E colour accuracy: mean, 95th percentile, share above 2 and 5, plus a Ridge-baseline residual outlier check |
| `equipment_monitoring.csv` | Multi-sensor telemetry: PCA T² / Q fitted on the first 60% of rows (healthy rows only if a label column exists) |

The Delta E column and any label column (`anomaly`, `fault`, `label`, `faulty`, …) are detected automatically. With labels, precision, recall and F1 are added. Extra charts appear in `results/`.

## 📁 Project structure
```
.
├── press_rip_forecaster.py   # full pipeline (single module)
├── requirements.txt
├── README.md
├── data/                     # optional external CSVs go here
└── results/                  # all outputs, regenerated each run
```

## 📦 Outputs
| File | Content |
|---|---|
| `results/dashboard.html` | One-page view of all results |
| `results/press_rip_telemetry.csv` | The 1,500-job dataset |
| `results/press_rip_decisions.csv` | Per-job scores, alarms, forecast, recommendation |
| `results/press_rip_report.png` | 3-panel chart: T², Q, queue forecast |
| `results/press_rip_actions.png`, `action_by_fault.csv` | Actions per fault type |
| `results/press_rip_metrics.json` | Precision, recall, F1, thresholds, external results |

## ⚠️ Limitations
- Data is synthetic, so scores are optimistic compared with real presses.
- Short healthy window (400 jobs); alarm limits are computed on the training jobs.
- About 7% false alarms; a persistence rule would be needed in a plant.
- Isolation Forest adds mostly false alarms; decision thresholds are untuned and unvalidated with operators.

## 🔭 Future work
- [ ] Validate on real RIP and press logs
- [ ] Add a "k of n consecutive jobs" persistence rule
- [ ] Compare against a rolling z-score baseline
- [ ] Tune decision thresholds with operator feedback

## 🧰 Tech stack
Python · NumPy · pandas · scikit-learn · Matplotlib
