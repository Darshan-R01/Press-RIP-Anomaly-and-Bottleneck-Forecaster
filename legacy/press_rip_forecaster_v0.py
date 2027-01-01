#!/usr/bin/env python3
"""
Press & RIP Anomaly + Bottleneck Forecaster
===========================================

Connects prepress / RIP (DFE) workload characteristics with industrial
printing-press telemetry.

Pipeline
--------
1. Generate a sequential 1,500-job dataset (press_rip_telemetry.csv) with a
   healthy baseline (jobs 0..399) and three injected fault windows.
2. Fit Ridge baselines ONLY on the healthy window to predict expected channel
   pressures, delta_e and rip_time; residual = actual - predicted for all jobs.
3. Standardize residuals (scaler fitted on healthy), fit PCA(3) -> Hotelling T^2
   and Q (SPE) with 99th-percentile healthy limits, plus an Isolation Forest.
4. Train a GradientBoostingRegressor on the healthy window to forecast
   queue_delay from job + press features.
5. Workflow decision engine -> actionable prepress / DFE / press recommendations,
   a 3-panel report (press_rip_report.png) and precision / recall / F1 on the
   test window (jobs 400..1499).

Optional hooks evaluate external CSVs if present next to the script:
  * synthetic_data.csv        (Delta E colour accuracy)
  * equipment_monitoring.csv  (multi-sensor telemetry)

Usage:  python press_rip_forecaster.py [--data-dir data] [--out-dir results] [--seed 42]

Drop synthetic_data.csv and equipment_monitoring.csv into ./data to enable the
external evaluations; everything (CSV, charts, metrics, dashboard.html) lands in ./results.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import GradientBoostingRegressor, IsolationForest
from sklearn.linear_model import Ridge
from sklearn.metrics import precision_recall_fscore_support
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
SEED = 42
N_JOBS = 1500
HEALTHY_END = 400                      # healthy / training window = jobs 0..399
TEST_START = 400                       # test window = jobs 400..1499
SUBSTRATES = ["coated", "uncoated", "label_film"]
FAULT_WINDOWS = {                      # inclusive job ranges
    "rip_bottleneck": (450, 539),
    "magenta_head_fault": (850, 959),
    "delta_e_drift": (1220, 1359),
}
FAULT_COLORS = {"rip_bottleneck": "#f4a261", "magenta_head_fault": "#e76f9a",
                "delta_e_drift": "#6c9bd2"}

TARGETS = ["p_c", "p_m", "p_y", "p_k", "delta_e", "rip_time"]
RES_COLS = [f"{t}_res" for t in TARGETS]
PRESS_CH = {"p_c_res": "Cyan", "p_m_res": "Magenta", "p_y_res": "Yellow", "p_k_res": "Black"}

PRESS_FEATS = ["tac", "press_speed", "ink_temp", "complexity", "est_ink_ml"]
RIP_FEATS = ["pages", "complexity", "tac", "est_ink_ml", "rip_load"]
QUEUE_NUM = ["pages", "complexity", "tac", "est_ink_ml", "press_speed", "ink_temp"]
Z_STRONG = 3.0                         # |standardized residual| deemed "dominant"


# --------------------------------------------------------------------------- #
# 1. Data generation
# --------------------------------------------------------------------------- #
def generate_dataset(n: int = N_JOBS, seed: int = SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    sub = rng.choice(SUBSTRATES, size=n, p=[0.5, 0.3, 0.2])

    tac_rng = {"coated": (220, 320), "uncoated": (160, 260), "label_film": (180, 280)}
    lo = np.array([tac_rng[s][0] for s in sub])
    hi = np.array([tac_rng[s][1] for s in sub])
    tac = rng.uniform(lo, hi)

    pages = np.clip(rng.lognormal(4.2, 0.7, n), 5, 400).round().astype(int)
    complexity = np.clip(rng.beta(2.5, 3.5, n), 0.02, 0.98)

    ink_factor = pd.Series(sub).map({"coated": 1.0, "uncoated": 1.25, "label_film": 0.8}).to_numpy()
    est_ink = pages * (tac / 100) * 0.30 * ink_factor * (1 + rng.normal(0, 0.05, n))

    # slowly wandering ink temperature = benign operating shift (AR(1))
    ink_temp = np.empty(n)
    ink_temp[0] = 40.0
    for t in range(1, n):
        ink_temp[t] = 40 + 0.97 * (ink_temp[t - 1] - 40) + rng.normal(0, 0.35)

    base_speed = pd.Series(sub).map({"coated": 110, "uncoated": 100, "label_film": 70}).to_numpy()
    press_speed = base_speed - 12 * complexity + rng.normal(0, 2.0, n)

    dt = ink_temp - 40
    ds = (press_speed - 90) / 10
    dtac = (tac - 250) / 50
    p_off = pd.Series(sub).map({"coated": 0.0, "uncoated": -1.0, "label_film": 2.0}).to_numpy()
    p_base = {"p_c": 120, "p_m": 118, "p_y": 122, "p_k": 125}
    p_tac = {"p_c": 3.0, "p_m": 3.2, "p_y": 2.8, "p_k": 3.5}
    P = {c: p_base[c] + p_off + p_tac[c] * dtac + 1.5 * ds - 2.1 * dt + rng.normal(0, 0.8, n)
         for c in p_base}

    nozzle_health = np.clip(0.985 - 0.002 * np.abs(dt) + rng.normal(0, 0.004, n), 0, 1)

    de_off = pd.Series(sub).map({"coated": 0.0, "uncoated": 0.5, "label_film": 0.25}).to_numpy()
    delta_e = np.clip(1.1 + 0.35 * dtac + de_off + 0.4 * complexity + 0.03 * dt
                      + rng.normal(0, 0.12, n), 0.2, None)

    rip_load = pages * (0.6 + complexity) * tac / 250
    rip_extra = pd.Series(sub).map({"coated": 0.0, "uncoated": 0.0, "label_film": 1.5}).to_numpy()
    rip_time = (4 + rip_extra + 0.08 * rip_load * (1 + rng.normal(0, 0.04, n))
                + rng.normal(0, 1.0, n))
    print_time = 10 + 0.35 * pages * (100 / press_speed) * (1 + rng.normal(0, 0.03, n))

    true_fault = np.array(["none"] * n, dtype=object)

    # --- fault injection (after the healthy baseline 0..399) ----------------
    a, b = FAULT_WINDOWS["rip_bottleneck"]
    w = slice(a, b + 1)
    m = b - a + 1
    rip_time[w] = rip_time[w] * rng.uniform(2.5, 3.5, m) + 5
    true_fault[w] = "rip_bottleneck"

    a, b = FAULT_WINDOWS["magenta_head_fault"]
    w = slice(a, b + 1)
    m = b - a + 1
    sev = np.linspace(0.5, 1.0, m) + rng.normal(0, 0.05, m)
    nozzle_health[w] = np.clip(nozzle_health[w] - 0.12 * sev, 0, 1)
    P["p_m"][w] += 5.0 * sev
    delta_e[w] += 0.9 * sev
    true_fault[w] = "magenta_head_fault"

    a, b = FAULT_WINDOWS["delta_e_drift"]
    w = slice(a, b + 1)
    m = b - a + 1
    delta_e[w] += np.linspace(0.0, 3.0, m)
    true_fault[w] = "delta_e_drift"

    # --- sequential queue (depends on possibly-faulted rip_time) ------------
    queue = np.zeros(n)
    for t in range(n):
        prev_q = queue[t - 1] if t else 0.0
        prev_pt = print_time[t - 1] if t else 0.0
        queue[t] = max(0.0, 0.5 * prev_q + 0.8 * rip_time[t] - 0.15 * prev_pt
                       + 3 + rng.normal(0, 1.2))

    df = pd.DataFrame({
        "job_id": np.arange(n),
        "pages": pages, "complexity": complexity, "tac": tac,
        "substrate_type": sub, "est_ink_ml": est_ink,
        "press_speed": press_speed, "ink_temp": ink_temp,
        "p_c": P["p_c"], "p_m": P["p_m"], "p_y": P["p_y"], "p_k": P["p_k"],
        "nozzle_health": nozzle_health, "delta_e": delta_e,
        "rip_time": rip_time, "print_time": print_time, "queue_delay": queue,
        "true_fault": true_fault,
    })
    return df.round(4)


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["rip_load"] = out["pages"] * (0.6 + out["complexity"]) * out["tac"] / 250
    return out


# --------------------------------------------------------------------------- #
# 2. Baseline (Ridge) + residuals
# --------------------------------------------------------------------------- #
def make_ridge(num_cols: list[str]) -> Pipeline:
    pre = ColumnTransformer([
        ("num", StandardScaler(), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), ["substrate_type"]),
    ])
    return Pipeline([("pre", pre), ("ridge", Ridge(alpha=1.0))])


def fit_baselines(df: pd.DataFrame, healthy: np.ndarray):
    models, out = {}, df.copy()
    for t in TARGETS:
        feats = RIP_FEATS if t == "rip_time" else PRESS_FEATS
        cols = feats + ["substrate_type"]
        mdl = make_ridge(feats).fit(df.loc[healthy, cols], df.loc[healthy, t])
        models[t] = mdl
        out[f"{t}_pred"] = mdl.predict(df[cols])
        out[f"{t}_res"] = df[t] - out[f"{t}_pred"]
    return models, out


# --------------------------------------------------------------------------- #
# 3. Multivariate anomaly detection
# --------------------------------------------------------------------------- #
def fit_detectors(df: pd.DataFrame, healthy: np.ndarray, seed: int = SEED):
    scaler = StandardScaler().fit(df.loc[healthy, RES_COLS])
    Z = scaler.transform(df[RES_COLS])

    pca = PCA(n_components=3, random_state=seed).fit(Z[healthy])
    scores = pca.transform(Z)
    t2 = np.sum(scores ** 2 / pca.explained_variance_, axis=1)
    q = np.sum((Z - pca.inverse_transform(scores)) ** 2, axis=1)
    t2_thr = float(np.percentile(t2[healthy], 99))
    q_thr = float(np.percentile(q[healthy], 99))

    iso = IsolationForest(n_estimators=300, contamination=0.05, random_state=seed)
    iso.fit(Z[healthy])
    iso_flag = iso.predict(Z) == -1
    iso_score = -iso.score_samples(Z)          # higher = more anomalous

    return dict(Z=Z, t2=t2, q=q, t2_thr=t2_thr, q_thr=q_thr,
                iso_flag=iso_flag, iso_score=iso_score,
                pca_var=pca.explained_variance_ratio_.tolist())


# --------------------------------------------------------------------------- #
# 4. Queue-delay forecaster
# --------------------------------------------------------------------------- #
def fit_queue_forecaster(df: pd.DataFrame, healthy: np.ndarray, seed: int = SEED):
    cols = QUEUE_NUM + ["substrate_type"]

    def build():
        pre = ColumnTransformer([
            ("num", "passthrough", QUEUE_NUM),
            ("cat", OneHotEncoder(handle_unknown="ignore"), ["substrate_type"]),
        ])
        gbr = GradientBoostingRegressor(n_estimators=300, learning_rate=0.05, max_depth=3,
                                        subsample=0.8, random_state=seed)
        return Pipeline([("pre", pre), ("gbr", gbr)])

    Xh, yh = df.loc[healthy, cols], df.loc[healthy, "queue_delay"]
    # out-of-fold residuals give an honest alert limit (in-sample GBR residuals are too tight)
    oof = cross_val_predict(build(), Xh, yh, cv=KFold(5, shuffle=True, random_state=seed))
    alert_thr = float(np.percentile(yh.to_numpy() - oof, 99))
    model = build().fit(Xh, yh)
    forecast = model.predict(df[cols])
    return model, forecast, alert_thr, float(np.mean(np.abs(yh.to_numpy() - oof)))


# --------------------------------------------------------------------------- #
# 5. Workflow decision engine
# --------------------------------------------------------------------------- #
def build_decisions(df, det, forecast, q_alert_thr, healthy):
    high_ink_thr = float(df.loc[healthy, "est_ink_ml"].quantile(0.75))
    heavy_pages = float(df.loc[healthy, "pages"].quantile(0.75))
    rows = []
    for i, r in enumerate(df.itertuples(index=False)):
        z = det["Z"][i]
        alarm_t2 = det["t2"][i] > det["t2_thr"]
        alarm_q = det["q"][i] > det["q_thr"]
        alarm_if = bool(det["iso_flag"][i])
        alarm_mv = alarm_t2 or alarm_q or alarm_if
        q_res = r.queue_delay - forecast[i]
        q_alert = q_res > q_alert_thr
        high_ink = r.est_ink_ml >= high_ink_thr
        heavy = r.pages >= heavy_pages

        category, text, dom = "none", "No action - continue monitoring", "-"
        if alarm_mv or q_alert:
            order = [int(k) for k in np.argsort(-np.abs(z))]
            # root-cause priority: a strongly deviating channel pressure is the physical
            # cause (delta_e shifts are then a symptom), so it outranks delta_e_res.
            press_idx = [k for k in order if RES_COLS[k] in PRESS_CH]
            if press_idx and abs(z[press_idx[0]]) >= Z_STRONG:
                top = press_idx[0]
                second = next(k for k in order if k != top)
            else:
                top, second = order[0], order[1]
            dom = RES_COLS[top]

            def cat_msg(k):
                col, zk = RES_COLS[k], z[k]
                if col in PRESS_CH:
                    return "nozzle", (f"{PRESS_CH[col]} channel suspect ({col} z={zk:+.1f}, "
                                      f"nozzle_health={r.nozzle_health:.2f}): nozzle check & purge; "
                                      f"swap head if pressure residual persists")
                if col == "delta_e_res":
                    m = (f"ICC recalibration / re-profiling for {r.substrate_type} "
                         f"(delta_e={r.delta_e:.2f}, z={zk:+.1f})")
                    if high_ink:
                        m += "; high-ink job - review ink limit / TAC cap"
                    return "icc", m
                if zk <= 0:
                    return "none", "RIP faster than baseline - informational"
                if high_ink or heavy:
                    return "rip", (f"RIP bottleneck (rip_time z={zk:+.1f}): batch splitting / pre-RIP - "
                                   f"split job into smaller batches and pre-RIP heavy pages before press slot")
                return "rip", (f"RIP bottleneck (rip_time z={zk:+.1f}): reschedule behind light jobs "
                               f"and cap press speed to RIP throughput")

            queue_msg = (f"Speed capping / rescheduling: queue_delay {r.queue_delay:.0f}s vs forecast "
                         f"{forecast[i]:.0f}s - cap press speed and re-sequence heavy jobs")

            if abs(z[top]) >= Z_STRONG:
                category, text = cat_msg(top)
                if q_alert and category not in ("rip", "queue"):
                    text += " | " + queue_msg
                sc, sm = cat_msg(second)
                if abs(z[second]) >= Z_STRONG and sc != category and sc != "none":
                    if category == "nozzle" and sc == "icc":
                        text += (" | after purge re-check delta_e; re-profile ICC only if still "
                                 "out of tolerance")
                    else:
                        text += " | also: " + sm
            elif q_alert:
                category, text = "queue", queue_msg
            else:
                category = "watch"
                text = ("Low-confidence multivariate alert (no dominant residual) - watchlist, "
                        "re-check on next jobs")

        rows.append(dict(
            job_id=r.job_id, true_fault=r.true_fault, substrate_type=r.substrate_type,
            high_ink=bool(high_ink), T2=det["t2"][i], Q=det["q"][i], iso_score=det["iso_score"][i],
            alarm_T2=bool(alarm_t2), alarm_Q=bool(alarm_q), alarm_IF=alarm_if,
            alarm_multivariate=bool(alarm_mv), queue_forecast=forecast[i], queue_resid=q_res,
            alarm_queue=bool(q_alert), alarm_workflow=bool(alarm_mv or q_alert),
            dominant_signal=dom, action_category=category, recommendation=text))
    return pd.DataFrame(rows).round(4)


# --------------------------------------------------------------------------- #
# Reporting
# --------------------------------------------------------------------------- #
def prf(y_true, y_pred) -> dict:
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, average="binary", zero_division=0)
    return dict(precision=round(float(p), 4), recall=round(float(r), 4), f1=round(float(f), 4))


def plot_report(df, dec, det, forecast, q_alert_thr, path):
    x = df["job_id"].to_numpy()
    fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True)
    for ax in axes:
        for name, (a, b) in FAULT_WINDOWS.items():
            ax.axvspan(a, b, color=FAULT_COLORS[name], alpha=0.22, lw=0)
        ax.axvline(HEALTHY_END, color="k", ls=":", lw=1)
        ax.grid(alpha=0.25)

    axes[0].semilogy(x, det["t2"], lw=0.8, color="#264653")
    axes[0].axhline(det["t2_thr"], color="crimson", ls="--", lw=1.2, label="99th pct healthy limit")
    axes[0].set_ylabel("Hotelling T²")
    axes[0].set_title("Press & RIP Anomaly + Bottleneck Forecaster")
    axes[0].legend(loc="upper left")

    axes[1].semilogy(x, det["q"], lw=0.8, color="#2a9d8f")
    axes[1].axhline(det["q_thr"], color="crimson", ls="--", lw=1.2, label="99th pct healthy limit")
    axes[1].set_ylabel("Q-residual (SPE)")
    axes[1].legend(loc="upper left")

    axes[2].plot(x, df["queue_delay"], lw=0.9, color="#333333", label="actual queue_delay")
    axes[2].plot(x, forecast, lw=0.9, color="#e76f51", label="GBR forecast (healthy-trained)")
    axes[2].plot(x, forecast + q_alert_thr, lw=0.7, color="#e76f51", ls="--", alpha=0.7,
                 label="forecast + alert margin")
    axes[2].set_ylabel("queue_delay (s)")
    axes[2].set_xlabel("job index")
    handles, labels = axes[2].get_legend_handles_labels()
    handles += [Patch(color=c, alpha=0.4) for c in FAULT_COLORS.values()]
    labels += list(FAULT_COLORS)
    axes[2].legend(handles, labels, loc="upper left", ncol=3, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Optional external-CSV hooks
# --------------------------------------------------------------------------- #
LABEL_NAMES = {"anomaly", "is_anomaly", "fault", "is_fault", "label", "faulty", "target", "failure"}


def _label_col(df: pd.DataFrame):
    for c in df.columns:
        if c.lower() in LABEL_NAMES and df[c].dropna().nunique() <= 2:
            return c
    return None


def find_file(name: str, data_dir: str):
    here = Path(__file__).resolve().parent
    for d in (Path(data_dir), Path.cwd() / "data", Path.cwd(), here / "data", here):
        if (d / name).exists():
            return d / name
    return None


def evaluate_external_delta_e(path, plot_path=None):
    """Delta E colour-accuracy hook: summary stats + residual-based outlier check + chart."""
    if path is None:
        return None
    df = pd.read_csv(path)
    norm = {c: c.lower().replace("_", "").replace(" ", "").replace("*", "") for c in df.columns}
    de = next((c for c, n in norm.items() if n.startswith("deltae") or n in ("de", "de00")), None)
    if de is None:
        return {"file": str(path), "status": "no Delta E column found", "columns": list(df.columns)}
    vals = pd.to_numeric(df[de], errors="coerce").dropna()
    res = {"file": Path(path).name, "delta_e_column": de, "n": int(len(vals)),
           "mean": round(float(vals.mean()), 4), "p95": round(float(vals.quantile(0.95)), 4),
           "share_gt_2_(visible)": round(float((vals > 2).mean()), 4),
           "share_gt_5_(unacceptable)": round(float((vals > 5).mean()), 4)}
    lab = _label_col(df)
    feats = [c for c in df.select_dtypes("number").columns if c not in (de, lab)]
    z = flag = None
    if feats and len(df) >= 50:
        k = max(int(0.3 * len(df)), 20)
        sub = df[feats + [de]].apply(pd.to_numeric, errors="coerce").dropna()
        k = min(k, len(sub) - 1)
        mdl = Pipeline([("s", StandardScaler()), ("r", Ridge(alpha=1.0))]).fit(sub[feats].iloc[:k], sub[de].iloc[:k])
        resid = sub[de] - mdl.predict(sub[feats])
        z = ((resid - resid.iloc[:k].mean()) / (resid.iloc[:k].std() + 1e-9)).to_numpy()
        flag = np.abs(z) > 3
        res["baseline_residual_flag_rate_(|z|>3)"] = round(float(flag.mean()), 4)
        if lab is not None:
            res["vs_label"] = prf(df.loc[sub.index, lab].astype(int).to_numpy(), flag.astype(int))
    if plot_path is not None:
        fig, ax = plt.subplots(1, 2 if z is not None else 1, figsize=(13, 4.5), squeeze=False)
        ax = ax[0]
        ax[0].hist(vals, bins=40, color="#2a9d8f")
        ax[0].axvline(2, color="orange", ls="--", label="ΔE 2 (visible)")
        ax[0].axvline(5, color="crimson", ls="--", label="ΔE 5 (unacceptable)")
        ax[0].set(title=f"External Delta E distribution ({res['file']})", xlabel=de, ylabel="count")
        ax[0].legend()
        if z is not None:
            ax[1].plot(z, lw=0.7, color="#264653")
            ax[1].axhline(3, color="crimson", ls="--"); ax[1].axhline(-3, color="crimson", ls="--")
            ax[1].scatter(np.where(flag)[0], z[flag], s=8, color="crimson", label="flagged |z|>3")
            ax[1].set(title="Baseline-residual z-score (baseline = first 30% of rows)", xlabel="row")
            ax[1].legend()
        fig.tight_layout(); fig.savefig(plot_path, dpi=130); plt.close(fig)
        res["plot"] = Path(plot_path).name
    return res


def evaluate_external_multisensor(path, plot_path=None):
    """Multi-sensor hook: PCA T^2 / Q on healthy rows, same method as the main pipeline."""
    if path is None:
        return None
    df = pd.read_csv(path)
    lab = _label_col(df)
    num = [c for c in df.select_dtypes("number").columns if c != lab]
    if len(num) < 2:
        return {"file": str(path), "status": "fewer than 2 numeric sensor columns"}
    X = df[num].fillna(df[num].median())
    cut = int(0.6 * len(X))
    train = X.iloc[:cut]
    if lab is not None:
        train = train[df[lab].iloc[:cut].astype(int).to_numpy() == 0]
    if len(train) < 20:
        return {"file": str(path), "status": "not enough healthy rows to fit"}
    sc = StandardScaler().fit(train)
    Zall, Ztr = sc.transform(X), sc.transform(train)
    pca = PCA(n_components=min(3, len(num) - 1), random_state=SEED).fit(Ztr)

    def stats(Z):
        s = pca.transform(Z)
        return (np.sum(s ** 2 / pca.explained_variance_, axis=1),
                np.sum((Z - pca.inverse_transform(s)) ** 2, axis=1))

    t2_tr, q_tr = stats(Ztr)
    t2, q = stats(Zall)
    t2_thr, q_thr = np.percentile(t2_tr, 99), np.percentile(q_tr, 99)
    flag = (t2 > t2_thr) | (q > q_thr)
    res = {"file": Path(path).name, "sensors": num, "n": int(len(X)), "healthy_fit_rows": int(len(train)),
           "flag_rate_eval_part": round(float(flag[cut:].mean()), 4)}
    if lab is not None:
        res["vs_label_eval_part"] = prf(df[lab].astype(int).to_numpy()[cut:], flag[cut:].astype(int))
    if plot_path is not None:
        fig, ax = plt.subplots(2, 1, figsize=(13, 6), sharex=True)
        for a_, v, th, nm in ((ax[0], t2, t2_thr, "Hotelling T²"), (ax[1], q, q_thr, "Q-residual")):
            a_.semilogy(v + 1e-6, lw=0.7, color="#264653")
            a_.axhline(th, color="crimson", ls="--", label="99th pct (healthy fit rows)")
            a_.axvline(cut, color="k", ls=":")
            if lab is not None:
                a_.fill_between(np.arange(len(v)), 0, 1, where=df[lab].astype(int).to_numpy() == 1,
                                transform=a_.get_xaxis_transform(), color="orange", alpha=0.25, label="labelled fault")
            a_.set_ylabel(nm); a_.legend(loc="upper left")
        ax[0].set_title(f"External multi-sensor monitoring ({res['file']}) - fit on rows before dotted line")
        ax[1].set_xlabel("row")
        fig.tight_layout(); fig.savefig(plot_path, dpi=130); plt.close(fig)
        res["plot"] = Path(plot_path).name
    return res


# --------------------------------------------------------------------------- #
# Dashboard (single self-contained HTML)
# --------------------------------------------------------------------------- #
def build_dashboard(out: Path, metrics: dict, dec: pd.DataFrame, ct: pd.DataFrame):
    import base64
    from html import escape

    def img(name, alt):
        p = out / name
        if not p.exists():
            return ""
        return (f'<img alt="{alt}" src="data:image/png;base64,'
                f'{base64.b64encode(p.read_bytes()).decode()}">')

    prim = metrics["primary_multivariate_alarm (T2|Q|IsolationForest)"]
    kpi = "".join(f'<div class="k"><span>{n}</span><b>{v:.3f}</b></div>'
                  for n, v in (("Precision", prim["precision"]), ("Recall", prim["recall"]), ("F1", prim["f1"])))
    det = pd.DataFrame(metrics["per_detector"]).T
    rec = pd.Series(metrics["recall_by_fault (primary alarm)"], name="recall").to_frame()
    samples = []
    for f in FAULT_WINDOWS:
        s = dec[(dec.true_fault == f) & dec.alarm_workflow]
        for r in s.iloc[[0, len(s) // 2, len(s) - 1]].itertuples():
            samples.append(dict(fault=f, job=r.job_id, action=r.action_category, recommendation=r.recommendation))
    ext = metrics.get("external_hooks", {})
    ext_html = ""
    for key, title, png in (("delta_e", "External: Delta E accuracy (synthetic_data.csv)", "external_delta_e.png"),
                            ("multisensor", "External: multi-sensor telemetry (equipment_monitoring.csv)",
                             "external_multisensor.png")):
        r = ext.get(key)
        if r is None:
            ext_html += (f"<h2>{title}</h2><p class='n'>File not found - place it in <code>data/</code> "
                         f"and re-run.</p>")
        else:
            ext_html += (f"<h2>{title}</h2><pre>{escape(json.dumps(r, indent=2))}</pre>"
                         f"{img(png, title)}")
    css = ("body{font:15px system-ui;max-width:1200px;margin:24px auto;padding:0 16px;background:#fff;color:#222}"
           "img{max-width:100%}h1,h2{margin:.9em 0 .3em}.kp{display:flex;gap:14px}"
           ".k{border:1px solid #ddd;border-radius:10px;padding:10px 20px}.k span{display:block;color:#666;font-size:12px}"
           ".k b{font-size:26px}table{border-collapse:collapse;font-size:13px}td,th{border:1px solid #ddd;padding:4px 8px;"
           "text-align:left}pre{background:#f5f5f5;padding:10px;overflow:auto}.n{color:#777}"
           "@media(prefers-color-scheme:dark){body{background:#161616;color:#ddd}pre{background:#222}td,th,.k{border-color:#444}}")
    html = (f"<!doctype html><meta charset=utf-8><title>Press &amp; RIP Dashboard</title><style>{css}</style>"
            f"<h1>Press &amp; RIP Anomaly + Bottleneck Forecaster</h1>"
            f"<p class=n>Test window {metrics['test_window']} - {metrics['n_fault_test']} fault jobs of {metrics['n_test']}</p>"
            f"<div class=kp>{kpi}</div><h2>Monitoring report</h2>{img('press_rip_report.png', 'report')}"
            f"<h2>Per-detector scores (test window)</h2>{det.to_html()}"
            f"<h2>Recall by fault window</h2>{rec.to_html()}"
            f"<h2>Recommended action by true fault</h2>{img('press_rip_actions.png', 'actions')}{ct.to_html()}"
            f"<h2>Sample recommendations</h2>{pd.DataFrame(samples).to_html(index=False)}{ext_html}"
            f"<h2>Thresholds</h2><pre>{escape(json.dumps(metrics['thresholds'], indent=2))}</pre>")
    (out / "dashboard.html").write_text(html)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data", help="folder holding the optional external CSVs")
    ap.add_argument("--out-dir", default="results")
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    # 1) data
    raw = generate_dataset(N_JOBS, args.seed)
    raw.to_csv(out / "press_rip_telemetry.csv", index=False)
    df = add_features(raw)
    healthy = (df["job_id"] < HEALTHY_END).to_numpy()
    test = (df["job_id"] >= TEST_START).to_numpy()
    assert df.loc[healthy, "true_fault"].eq("none").all()

    # 2) baselines + residuals (healthy-only fit)
    _, df = fit_baselines(df, healthy)

    # 3) detectors (healthy-only fit)
    det = fit_detectors(df, healthy, args.seed)

    # 4) queue forecaster (healthy-only fit)
    _, forecast, q_thr, oof_mae = fit_queue_forecaster(df, healthy, args.seed)

    # 5) decisions + metrics
    dec = build_decisions(df, det, forecast, q_thr, healthy)
    dec.to_csv(out / "press_rip_decisions.csv", index=False)
    plot_report(df, dec, det, forecast, q_thr, out / "press_rip_report.png")

    y_true = (df["true_fault"] != "none").astype(int).to_numpy()
    t = test
    metrics = {
        "test_window": f"jobs {TEST_START}..{N_JOBS - 1}",
        "n_test": int(t.sum()), "n_fault_test": int(y_true[t].sum()),
        "thresholds": {"T2_p99": round(det["t2_thr"], 3), "Q_p99": round(det["q_thr"], 3),
                       "queue_alert_margin_s": round(q_thr, 3)},
        "pca_explained_variance_ratio": [round(v, 4) for v in det["pca_var"]],
        "primary_multivariate_alarm (T2|Q|IsolationForest)":
            prf(y_true[t], dec["alarm_multivariate"].to_numpy()[t].astype(int)),
        "workflow_alarm (T2|Q|IF|queue_alert)":
            prf(y_true[t], dec["alarm_workflow"].to_numpy()[t].astype(int)),
        "per_detector": {
            "T2": prf(y_true[t], dec["alarm_T2"].to_numpy()[t].astype(int)),
            "Q": prf(y_true[t], dec["alarm_Q"].to_numpy()[t].astype(int)),
            "IsolationForest": prf(y_true[t], dec["alarm_IF"].to_numpy()[t].astype(int)),
            "queue_alert": prf(y_true[t], dec["alarm_queue"].to_numpy()[t].astype(int)),
        },
        "recall_by_fault (primary alarm)": {
            f: round(float(dec.loc[(dec.true_fault == f), "alarm_multivariate"].mean()), 4)
            for f in FAULT_WINDOWS},
        "healthy_false_alarm_rate_in_test (primary alarm)": round(float(
            dec.loc[t & (dec.true_fault == "none").to_numpy(), "alarm_multivariate"].mean()), 4),
        "queue_forecast_MAE_s": {
            "healthy_oof": round(oof_mae, 3),
            "test_normal_jobs": round(float(np.mean(np.abs(
                df["queue_delay"] - forecast)[t & (df.true_fault == "none").to_numpy()])), 3),
            "test_fault_jobs": round(float(np.mean(np.abs(
                df["queue_delay"] - forecast)[t & (df.true_fault != "none").to_numpy()])), 3)},
    }
    f_de = find_file("synthetic_data.csv", args.data_dir)
    f_ms = find_file("equipment_monitoring.csv", args.data_dir)
    metrics["external_hooks"] = {
        "delta_e": evaluate_external_delta_e(f_de, out / "external_delta_e.png"),
        "multisensor": evaluate_external_multisensor(f_ms, out / "external_multisensor.png")}
    (out / "press_rip_metrics.json").write_text(json.dumps(metrics, indent=2))

    ct = pd.crosstab(dec.loc[t, "true_fault"], dec.loc[t, "action_category"])
    ct.to_csv(out / "action_by_fault.csv")
    ax = ct.plot(kind="bar", stacked=True, figsize=(9, 4.5), rot=0, colormap="Set2")
    ax.set(title="Recommended action category by true fault (test window)", ylabel="jobs")
    ax.figure.tight_layout(); ax.figure.savefig(out / "press_rip_actions.png", dpi=130); plt.close(ax.figure)
    build_dashboard(out, metrics, dec, ct)

    # console summary
    print(json.dumps(metrics, indent=2))
    print("\nAction category by true fault (all jobs >= 400):")
    print(pd.crosstab(dec.loc[t, "true_fault"], dec.loc[t, "action_category"]))
    print("\nSample recommendations:")
    for f in FAULT_WINDOWS:
        s = dec[(dec.true_fault == f) & dec.alarm_workflow].iloc[len(dec[(dec.true_fault == f) & dec.alarm_workflow]) // 2]
        print(f"  [{f}] job {int(s.job_id)}: {s.recommendation}")
    print(f"\nSaved to {out.resolve()}: press_rip_telemetry.csv, press_rip_decisions.csv, "
          f"press_rip_report.png, press_rip_metrics.json, dashboard.html")


if __name__ == "__main__":
    main()
