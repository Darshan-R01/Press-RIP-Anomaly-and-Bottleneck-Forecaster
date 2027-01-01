"""Fit / score / persist the full system."""
from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from press_rip import __version__
from press_rip.baseline import TARGETS, BaselineModels
from press_rip.config import Config
from press_rip.data import validate_input
from press_rip.decision import DecisionEngine
from press_rip.detectors import ResidualMonitor, cusum, persist
from press_rip.forecaster import QueueForecaster

log = logging.getLogger("press_rip")
UPPER_ONLY = [False, False, False, False, False, True]      # rip_time: only "slower" matters


@dataclass
class Bundle:
    cfg: Config
    baseline: BaselineModels
    monitor: ResidualMonitor
    forecaster: QueueForecaster
    high_ink_thr: float
    heavy_pages_thr: float
    version: str
    trained_at: str
    n_train: int


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    d = validate_input(df).sort_values("job_id").reset_index(drop=True)
    d["rip_load"] = d["pages"] * (0.6 + d["complexity"]) * d["tac"] / 250
    return d


def fit_bundle(df: pd.DataFrame, cfg: Config) -> Bundle:
    d = prepare(df)
    h = d[d["job_id"] < cfg.healthy_end].copy()
    if len(h) < 100:
        raise ValueError(f"Need >= 100 healthy jobs (job_id < {cfg.healthy_end}); got {len(h)}")
    if "true_fault" in h and (h["true_fault"] != "none").any():
        raise ValueError("Healthy training window contains labelled faults")
    base = BaselineModels(cfg.ridge_alpha, cfg.cv_folds, cfg.seed).fit(h)
    oof = base.oof_pred_
    R = h[TARGETS].to_numpy() - oof[[f"{t}_pred" for t in TARGETS]].to_numpy()
    mon = ResidualMonitor(cfg.pca_components, cfg.limit_quantile, cfg.iforest_contamination,
                          cfg.iforest_estimators, cfg.seed).fit(R)
    h["rip_time_pred"] = oof["rip_time_pred"].to_numpy()
    fc = QueueForecaster(cfg.gbr_estimators, cfg.gbr_learning_rate, cfg.gbr_max_depth,
                         cfg.queue_quantile, cfg.cv_folds, cfg.seed).fit(h)
    log.info("fitted on %d healthy jobs | T2 limit %.2f | Q limit %.2f | queue margin %.2fs",
             len(h), mon.t2_limit_, mon.q_limit_, fc.limit_)
    return Bundle(cfg, base, mon, fc, float(h["est_ink_ml"].quantile(cfg.high_ink_quantile)),
                  float(h["pages"].quantile(0.75)), __version__,
                  datetime.now(timezone.utc).isoformat(timespec="seconds"), len(h))


def score_stream(bundle: Bundle, df: pd.DataFrame, in_sample: bool = False) -> pd.DataFrame:
    """Per-job residuals, T2/Q, IF, CUSUM and queue statistics (no alert logic).

    `in_sample=True` swaps in out-of-fold predictions for the training jobs so that
    plots/reports of the training window are not optimistic. Jobs must be contiguous
    and in time order (lag features and CUSUM use the preceding jobs).
    """
    cfg, d = bundle.cfg, prepare(df)
    pred = bundle.baseline.predict(d)
    oof, qoof = bundle.baseline.oof_pred_, bundle.forecaster.oof_forecast_
    m = d["job_id"].isin(oof.index).to_numpy() if in_sample else np.zeros(len(d), bool)
    if m.any():
        pred.loc[m, oof.columns] = oof.loc[d.loc[m, "job_id"]].to_numpy()
    R = d[TARGETS].to_numpy() - pred[[f"{t}_pred" for t in TARGETS]].to_numpy()
    mo = bundle.monitor.transform(R)
    cs = cusum(mo["Z"], cfg.cusum_k, cfg.cusum_h, cfg.z_clip, UPPER_ONLY, cfg.cusum_cap)
    dq = d.copy()
    dq["rip_time_pred"] = pred["rip_time_pred"].to_numpy()
    fore = bundle.forecaster.predict(dq)
    if m.any():
        fore[m] = qoof.loc[d.loc[m, "job_id"]].to_numpy()
    out = pd.DataFrame({"job_id": d["job_id"]})
    if "true_fault" in d:
        out["true_fault"] = d["true_fault"]
    for j, t in enumerate(TARGETS):
        out[f"{t}_res"] = R[:, j]
    for j, t in enumerate(TARGETS):
        out[f"z_{t}"] = mo["Z"][:, j]
    for j, t in enumerate(TARGETS):
        out[f"cs_{t}"] = cs[:, j]
    out["T2"], out["Q"], out["if_score"] = mo["t2"], mo["q"], mo["if_score"]
    out["raw_t2q"] = (mo["t2"] > bundle.monitor.t2_limit_) | (mo["q"] > bundle.monitor.q_limit_)
    out["raw_iforest"] = mo["if_flag"]
    out["raw_cusum"] = cs.max(axis=1) >= cfg.cusum_h
    out["queue_forecast"] = fore
    out["queue_resid"] = d["queue_delay"].to_numpy() - fore
    out["raw_queue"] = out["queue_resid"] > bundle.forecaster.limit_
    return out


def default_use(cfg: Config) -> dict:
    return {"t2q": True, "cusum": True, "queue": True, "iforest": cfg.iforest_in_alarm}


def raw_alarm(sc: pd.DataFrame, use: dict) -> np.ndarray:
    r = np.zeros(len(sc), bool)
    for key, col in (("t2q", "raw_t2q"), ("iforest", "raw_iforest"), ("cusum", "raw_cusum"), ("queue", "raw_queue")):
        if use.get(key):
            r |= sc[col].to_numpy()
    return r


def make_alert(sc: pd.DataFrame, use: dict, k: int, n: int):
    raw = raw_alarm(sc, use)
    alert = persist(raw, k, n)
    watch = (~alert) & (raw | sc["raw_iforest"].to_numpy())
    return alert, watch


def decide(bundle: Bundle, d: pd.DataFrame, sc: pd.DataFrame, alert, watch, z_strong: float | None = None):
    cfg = bundle.cfg
    eng = DecisionEngine(cfg.z_strong if z_strong is None else z_strong, cfg.cusum_h,
                         bundle.high_ink_thr, bundle.heavy_pages_thr)
    z = sc[[f"z_{t}" for t in TARGETS]].to_numpy()
    cs = sc[[f"cs_{t}" for t in TARGETS]].to_numpy()
    return eng.recommend(d, z, cs, alert, watch, sc["raw_queue"].to_numpy(), sc["queue_forecast"].to_numpy())


def analyze(bundle: Bundle, df: pd.DataFrame, in_sample: bool = False, use: dict | None = None,
            k: int | None = None, n: int | None = None, z_strong: float | None = None) -> pd.DataFrame:
    """End to end: scores + alert/watch flags + recommendation for every job."""
    cfg = bundle.cfg
    d = prepare(df)
    sc = score_stream(bundle, d, in_sample=in_sample)
    alert, watch = make_alert(sc, use or default_use(cfg), cfg.persist_k if k is None else k,
                              cfg.persist_n if n is None else n)
    rec = decide(bundle, d, sc, alert, watch, z_strong)
    out = pd.concat([sc, rec], axis=1)
    out.insert(1, "alert", alert)
    out.insert(2, "watch", watch)
    for c in ("substrate_type", "delta_e", "queue_delay", "est_ink_ml"):
        out[c] = d[c].to_numpy()
    return out


def save_bundle(bundle: Bundle, path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path)
    return path


def load_bundle(path) -> Bundle:
    b = joblib.load(path)
    if not isinstance(b, Bundle):
        raise TypeError(f"{path} is not a press_rip model bundle")
    if b.version.split(".")[0] != __version__.split(".")[0]:
        raise ValueError(f"Model version {b.version} is incompatible with package {__version__}; retrain")
    return b
