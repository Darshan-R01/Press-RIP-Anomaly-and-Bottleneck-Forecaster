<h1 align="center">🖨️ Press &amp; RIP Anomaly + Bottleneck Forecaster</h1>

<p align="center">
  Residual-based anomaly detection and queue-delay forecasting that links <b>prepress / RIP (DFE)</b> workload with <b>industrial press telemetry</b> — packaged as a tested, configurable Python project with a CLI, saved models, and a results dashboard.
</p>

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white">
  <img alt="scikit-learn" src="https://img.shields.io/badge/scikit--learn-1.3%2B-F7931E?logo=scikitlearn&logoColor=white">
  <img alt="Tests" src="https://img.shields.io/badge/tests-22%20passing-brightgreen">
  <img alt="Lint" src="https://img.shields.io/badge/lint-ruff-261230">
  <img alt="License" src="https://img.shields.io/badge/license-MIT-blue">
  <img alt="Data" src="https://img.shields.io/badge/data-synthetic-lightgrey">
</p>

---

## 📌 Contents
[Problem](#-problem) · [Architecture](#-architecture) · [What changed in v1.0](#-what-changed-in-v10-weakness--fix) · [Results](#-results) · [Quick start](#-quick-start) · [CLI](#-cli) · [Using real data](#-using-your-own--external-data) · [Project layout](#-project-layout) · [Limitations](#-limitations--honest-notes) · [Roadmap](#-roadmap)

## 🎯 Problem
In digital printing, throughput and quality problems come from two linked places: the **RIP/DFE** that prepares the job and the **press** that prints it. A slow RIP starves the press and builds a queue; a clogged printhead or colour drift ruins output. Raw thresholds fail because pressures, delta E and RIP time all shift *normally* with job content (ink coverage, pages, substrate, ink temperature).

This project **removes the expected, workload-driven part of each signal**, monitors what is left, and turns each alert into an **operator action**: nozzle check & purge, ICC re-profiling, batch splitting / pre-RIP, or speed capping / rescheduling.

## 🧭 Architecture
```mermaid
flowchart LR
    A[Job stream<br/>RIP inputs + press telemetry] --> V[Schema & range validation]
    V --> B[Ridge baselines<br/>healthy jobs 0-399 only<br/>out-of-fold residuals]
    B --> R[Residuals]
    R --> M1[PCA 3: Hotelling T² + Q<br/>99th-pct limits]
    R --> M2[CUSUM drift<br/>per channel]
    R --> M3[Isolation Forest<br/>watchlist only]
    B -->|expected RIP time| F[Gradient Boosting<br/>queue-delay forecast<br/>+ lag features]
    M1 --> P[k-of-n persistence]
    M2 --> P
    F --> P
    P --> D[Decision engine<br/>root-cause ranking]
    M3 --> D
    D --> O[Alert + action + severity]
```

| Stage | Method |
|---|---|
| Baseline | Ridge + `ColumnTransformer` + `OneHotEncoder` (substrate) predicting `p_c p_m p_y p_k delta_e rip_time`, fitted on healthy jobs only |
| Limits | 5-fold **out-of-fold** healthy residuals → T²/Q 99th-percentile limits that are not optimistic |
| Detection | PCA(3) Hotelling T² + Q (SPE), two-sided **CUSUM** for slow drift, Isolation Forest (contamination 0.05) |
| Alerting | Raw alarms must satisfy a **k-of-n persistence rule** before an alert fires |
| Forecast | `GradientBoostingRegressor` for `queue_delay` using workload, *expected* RIP time and lagged print history (no faulted signal as input) |
| Decisions | Evidence strength per channel = max(\|z\|/z_strong, CUSUM/h); a strongly deviating pressure outranks delta E (a failing nozzle also raises delta E) |

## 🔧 What changed in v1.0 (weakness → fix)
| # | Weakness in the first version | Fix in this version |
|---|---|---|
| 1 | Synthetic data too easy; single stream | Fault **severity** knob (1.0 → 0.1), benign glitch events, 15 independent streams per severity |
| 2 | Limits computed on training residuals (optimistic) | **Out-of-fold** residuals for all healthy-window statistics |
| 3 | ~7% false alarms | **k-of-n persistence**, tuned on separate validation streams with a false-alarm budget |
| 4 | Weak Isolation Forest adding false alarms | Demoted to a **watch** flag; ablation shows its effect |
| 5 | Slow drift found late | **CUSUM** on residuals (short alarm tail by capping the statistic) |
| 6 | Hand-picked decision thresholds | `z_strong` tuned on validation streams; **recommendation accuracy** measured |
| 7 | No baseline comparison | Compared against a rolling z-score and a plain residual-threshold baseline |
| 8 | Queue forecaster ignored history | Lag features + fault-free *expected* RIP time as input |
| 9 | One seed, no uncertainty | Mean ± 95% CI over independent seeds; evaluation seeds never used for tuning |
| – | Not production-shaped | Package, YAML config, CLI, validation, saved model bundle, logging, 22 tests, CI, Dockerfile |

## 📊 Results
Fit on each stream's healthy window (jobs 0–399); scored on jobs 400–1499. **15 independent synthetic streams per severity**, seeds disjoint from tuning seeds. Mean ± 95% CI. Tuned settings: persistence **2-of-2**, `z_strong` **4.0**.

| Fault severity | Precision | Recall | F1 | False alerts / 100 healthy jobs | Recommendation accuracy |
|---|---|---|---|---|---|
| 1.0 (strong) | 0.961 | 0.959 | **0.960 ± 0.004** | 1.73 | 99.3% |
| 0.5 | 0.962 | 0.927 | **0.944 ± 0.005** | 1.63 | 98.8% |
| 0.25 (subtle) | 0.961 | 0.862 | **0.909 ± 0.008** | 1.58 | 93.6% |
| 0.1 (very subtle) | 0.952 | 0.538 | **0.686 ± 0.023** | 1.22 | 93.2% |

Recall by fault at severity 1.0 — RIP bottleneck 99% (alert on the 2nd job of the window), magenta head fault 99% (≈2nd job), delta E drift 92% (≈11 jobs; the drift starts gradually).

### Ablation and baselines (F1, mean of 15 streams)
| Method | Sev 1.0 | Sev 0.5 | Sev 0.25 | Sev 0.1 |
|---|---|---|---|---|
| T² + Q | 0.950 | 0.771 | 0.479 | 0.044 |
| T² + Q + Isolation Forest | 0.957 | 0.829 | 0.533 | 0.085 |
| T² + Q + CUSUM | **0.966** | **0.949** | **0.913** | **0.687** |
| **Full system** (T² + Q + CUSUM + queue) | 0.960 | 0.944 | 0.909 | 0.686 |
| Full system, no persistence | 0.925 | 0.911 | 0.879 | 0.692 |
| Baseline: residual \|z\| > 3 | 0.956 | 0.792 | 0.562 | 0.066 |
| Baseline: rolling z-score (raw signals) | 0.009 | 0.003 | 0.002 | 0.002 |

**What this says, plainly**
- Against strong faults a simple residual threshold is about as good as the full system. The benefit of the design shows up on **subtle faults**: at severity 0.25 the full system scores 0.909 vs 0.562, and at 0.5, 0.944 vs 0.792. CUSUM is what makes that difference.
- **Persistence** cuts false alerts from 5.7 to 1.7 per 100 healthy jobs for a small recall cost.
- Removing the **baseline modelling** step is not an option: the rolling z-score on raw signals fails (F1 ≈ 0.01) because normal workload variation swamps it.
- The **queue alarm** adds no F1 over T² + Q + CUSUM on this data (the queue is driven by RIP time, already caught); it is kept because it provides the bottleneck *forecast*, and it would matter on real systems where queues have other causes.
- Below severity ≈ 0.1 detection breaks down (recall 0.54); that limit is reported, not hidden.

![Monitoring report](results/press_rip_report.png)
*Hotelling T², Q with persistent alerts, and actual vs forecast queue delay. Shaded bands = injected faults.*

![Ablation](results/benchmark_variants.png)
![Severity](results/benchmark_severity.png)
![Actions](results/press_rip_actions.png)

> ⚠️ All results come from a **synthetic** generator written alongside the detectors. They validate the method, not performance on a real press. See [Limitations](#-limitations--honest-notes).

## 🚀 Quick start
```bash
git clone https://github.com/Darshan-R01/Press-RIP-Anomaly-and-Bottleneck-Forecaster.git
cd Press-RIP-Anomaly-and-Bottleneck-Forecaster
pip install -e ".[dev]"
pytest -q                 # 22 tests
press-rip run             # tune → train → benchmark → report (~2–3 min)
```
Open **`results/dashboard.html`**. With Docker: `docker build -t press-rip . && docker run --rm -v $(pwd)/results:/app/results press-rip`.

## 💻 CLI
| Command | Purpose |
|---|---|
| `press-rip run [--seeds N] [--config cfg.yaml]` | Everything: tuning, reference stream, benchmark, external data, dashboard |
| `press-rip generate --out data/jobs.csv [--severity 0.5]` | Write a synthetic job stream |
| `press-rip train --data jobs.csv --model-dir models` | Fit on the healthy window, save `bundle.joblib` |
| `press-rip score --model models/bundle.joblib --input new_jobs.csv --out results/scored.csv` | Score new jobs: alert, severity, action, recommendation |
| `press-rip evaluate --seeds 15` | Benchmark only |

Configuration lives in `configs/default.yaml` (any field of `press_rip.config.Config`).

**Scoring your own jobs:** the CSV needs the columns `substrate_type, pages, complexity, tac, est_ink_ml, press_speed, ink_temp, p_c, p_m, p_y, p_k, nozzle_health, delta_e, rip_time, print_time, queue_delay` (plus optional `job_id`). Rows must be contiguous and in time order; inputs are validated and bad data raises a clear error.

## 🔌 Using your own / external data
- Put real press/RIP logs in the schema above and run `train` on a CSV whose first ≥100 jobs (by `job_id < healthy_end`) are known-healthy.
- Optional evaluation files in `data/`: **`synthetic_data.csv`** (Delta E accuracy check) and **`equipment_monitoring.csv`** (multi-sensor PCA T²/Q check). Columns and an optional label column (`anomaly`, `fault`, `label`, `faulty`, …) are auto-detected; with labels you also get precision/recall/F1. Charts are written to `results/`. Data files are git-ignored; link to public sources instead of committing them.

## 📁 Project layout
```
├── src/press_rip/
│   ├── config.py      # Config dataclass + YAML
│   ├── data.py        # generator + input validation
│   ├── baseline.py    # Ridge baselines, out-of-fold predictions
│   ├── detectors.py   # T²/Q, Isolation Forest, CUSUM, persistence
│   ├── forecaster.py  # queue-delay model with lag features
│   ├── decision.py    # action engine
│   ├── pipeline.py    # fit / score / save / load
│   ├── evaluate.py    # metrics, baselines, ablation, benchmark, tuning
│   ├── external.py    # optional external-CSV evaluation
│   ├── report.py      # charts + HTML dashboard
│   └── cli.py
├── tests/             # 22 tests (no-leakage, validation, persistence, CUSUM, CLI round-trip, ...)
├── configs/default.yaml
├── results/           # dashboard.html, charts, benchmark CSVs, metrics JSON
├── Dockerfile · Makefile · pyproject.toml · .github/workflows/ci.yml
```

## ⚠️ Limitations & honest notes
- **Synthetic data.** Real faults are subtler, noisier and non-stationary. Validate on real logs before trusting any number here.
- **Tuning generalises slightly worse than it looks:** persistence was tuned for ≤2.0 false alerts/100 healthy jobs on validation streams and lands at 1.2–1.7 on fresh streams, but that is still a synthetic-to-synthetic transfer.
- **Detection delay:** slow delta E drift is caught after ≈11 jobs at strong severity and ≈24 at severity 0.25.
- **Healthy window is assumed clean.** Labelled faults in it are rejected; unlabelled contamination would inflate limits.
- **Scoring needs contiguous, time-ordered jobs** (lag features and CUSUM use the preceding jobs).
- The Dockerfile and GitHub Actions workflow are provided but were not executed in the authoring environment; the equivalent commands (`ruff`, `pytest`, `press-rip run`) were.

## 🗺️ Roadmap
- [ ] Validate on real RIP and press logs; re-tune thresholds with operator feedback
- [ ] Online/streaming scorer with state persistence between calls
- [ ] Concept-drift handling (periodic re-baselining on confirmed-healthy jobs)
- [ ] Per-press models and fleet-level roll-ups

## 🧰 Tech stack
Python · NumPy · pandas · scikit-learn · Matplotlib · joblib · PyYAML · pytest · ruff

## 📄 License
MIT

> The original single-file prototype is kept in `legacy/` for reference.
