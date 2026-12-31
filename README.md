# Press & RIP Anomaly + Bottleneck Forecaster

Links prepress/RIP (DFE) workload features with press telemetry: healthy-window Ridge baselines -> residuals ->
PCA (Hotelling T², Q) + Isolation Forest -> GradientBoosting queue-delay forecast -> workflow recommendations.

## Layout
```
press_rip_project/
  press_rip_forecaster.py   whole pipeline (one module)
  requirements.txt
  data/                     put synthetic_data.csv and equipment_monitoring.csv here (optional)
  results/                  all outputs (regenerated on every run)
```

## Run
```
pip install -r requirements.txt
python press_rip_forecaster.py            # then open results/dashboard.html
```
Options: `--data-dir data  --out-dir results  --seed 42`

## Optional external evaluation
Copy your two CSVs into `data/` (exact names) and re-run.
- `synthetic_data.csv`: Delta E column auto-detected (Delta_E, DeltaE, DE, ...). Reports mean/p95/share >2 and >5,
  and a Ridge-baseline residual outlier check (baseline = first 30% rows). If a label column exists
  (anomaly/fault/label/faulty/...), precision/recall/F1 are added.
- `equipment_monitoring.csv`: numeric columns are the sensors; PCA T²/Q fit on the first 60% (healthy rows only
  when a label column exists), evaluated on the remaining 40%.

## Results (in `results/`)
| File | Content |
|---|---|
| dashboard.html | one-page view of everything below (open in a browser) |
| press_rip_telemetry.csv | the 1,500-job dataset |
| press_rip_decisions.csv | per-job scores, alarms, forecast, recommendation |
| press_rip_report.png | T², Q, actual vs forecast queue delay |
| press_rip_actions.png / action_by_fault.csv | recommended actions per fault type |
| press_rip_metrics.json | precision/recall/F1 (test jobs 400..1499), thresholds, external results |
| external_delta_e.png, external_multisensor.png | only created when the matching CSV is present |
