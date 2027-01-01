"""Evaluation: metrics, baselines, ablations, multi-seed benchmark, severity sweep, tuning."""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_fscore_support

from press_rip.baseline import TARGETS
from press_rip.config import Config
from press_rip.data import generate_dataset
from press_rip.decision import EXPECTED_CATEGORY
from press_rip.pipeline import decide, fit_bundle, make_alert, persist, prepare, raw_alarm, score_stream

log = logging.getLogger("press_rip")
FULL = "Full system"
VARIANTS = {
    "T2 + Q": {"t2q": True},
    "T2 + Q + IsolationForest": {"t2q": True, "iforest": True},
    "T2 + Q + CUSUM": {"t2q": True, "cusum": True},
    FULL: {"t2q": True, "cusum": True, "queue": True},
}
NO_PERSIST = "Full system, no persistence"
B_ROLL = "Baseline: rolling z-score"
B_RES = "Baseline: residual |z|>3"
FAULTS = list(EXPECTED_CATEGORY)


def prf(y, p) -> tuple[float, float, float]:
    a, b, c, _ = precision_recall_fscore_support(y, p, average="binary", zero_division=0)
    return float(a), float(b), float(c)


def rolling_z_raw(d: pd.DataFrame, window: int = 50, thr: float = 3.0) -> np.ndarray:
    """Naive baseline: each raw signal vs. its own causal rolling mean/std."""
    x = d[TARGETS]
    mu = x.rolling(window, min_periods=20).mean().shift(1)
    sd = x.rolling(window, min_periods=20).std().shift(1)
    return ((x - mu) / sd).abs().gt(thr).any(axis=1).to_numpy()


def resid_z_raw(sc: pd.DataFrame, thr: float = 3.0) -> np.ndarray:
    return sc[[f"z_{t}" for t in TARGETS]].abs().gt(thr).any(axis=1).to_numpy()


def stream_metrics(truth: pd.Series, alert: np.ndarray, cfg: Config) -> dict:
    """Job-level P/R/F1 on the test window + event-level detection and false alarms."""
    fault = truth.to_numpy()
    idx = np.arange(len(fault))
    test = idx >= cfg.test_start
    y = fault != "none"
    p, r, f1 = prf(y[test], alert[test])
    healthy_test = test & ~y
    out = {"precision": p, "recall": r, "f1": f1,
           "far_per100": float(alert[healthy_test].mean() * 100) if healthy_test.any() else 0.0}
    for name, (a, b) in cfg.windows().items():
        seg = alert[a:b + 1]
        out[f"recall_{name}"] = float(seg.mean())
        out[f"delay_{name}"] = float(np.argmax(seg)) if seg.any() else np.nan
    return out


def variant_alerts(bundle, d, sc, k, n) -> dict:
    out = {name: make_alert(sc, use, k, n)[0] for name, use in VARIANTS.items()}
    out[NO_PERSIST] = raw_alarm(sc, VARIANTS[FULL])
    out[B_ROLL] = persist(rolling_z_raw(d), k, n)
    out[B_RES] = persist(resid_z_raw(sc), k, n)
    return out


def rec_accuracy(bundle, d, sc, alert, watch, z_strong) -> float:
    rec = decide(bundle, d, sc, alert, watch, z_strong)
    truth = sc["true_fault"].to_numpy()
    cat = rec["action_category"].to_numpy()
    sel = alert & (truth != "none") & (np.arange(len(d)) >= bundle.cfg.test_start)
    if not sel.any():
        return float("nan")
    return float(np.mean([cat[i] in EXPECTED_CATEGORY[truth[i]] for i in np.where(sel)[0]]))


def benchmark(cfg: Config, seeds: list[int], severities) -> pd.DataFrame:
    """Fit on each seeded stream's healthy window; evaluate every variant on its test window."""
    rows = []
    for sev in severities:
        for seed in seeds:
            d = prepare(generate_dataset(cfg, seed, sev))
            bundle = fit_bundle(d, cfg)
            sc = score_stream(bundle, d)
            alerts = variant_alerts(bundle, d, sc, cfg.persist_k, cfg.persist_n)
            for name, a in alerts.items():
                m = stream_metrics(sc["true_fault"], a, cfg)
                if name == FULL:
                    al, wa = make_alert(sc, VARIANTS[FULL], cfg.persist_k, cfg.persist_n)
                    m["rec_accuracy"] = rec_accuracy(bundle, d, sc, al, wa, cfg.z_strong)
                rows.append({"severity": sev, "seed": seed, "variant": name, **m})
        log.info("benchmark severity %.2f done (%d seeds)", sev, len(seeds))
    return pd.DataFrame(rows)


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    """Mean, std and 95% CI (normal approx.) per (severity, variant)."""
    metrics = [c for c in df.columns if c not in ("severity", "seed", "variant")]
    g = df.groupby(["severity", "variant"], sort=False)
    mean, std, cnt = g[metrics].mean(), g[metrics].std(), g[metrics].count()
    ci = 1.96 * std / np.sqrt(cnt.clip(lower=1))
    out = mean.add_suffix("_mean").join(std.add_suffix("_std")).join(ci.add_suffix("_ci95"))
    out["n_seeds"] = g.size()
    return out.reset_index()


def tune(cfg: Config) -> dict:
    """Pick persistence (k, n) and z_strong on *validation* streams (disjoint seeds)."""
    cache = []
    for sev in cfg.val_severities:
        for seed in cfg.val_seeds:
            d = prepare(generate_dataset(cfg, seed, sev))
            b = fit_bundle(d, cfg)
            cache.append((b, d, score_stream(b, d)))
    grid = [(1, 1), (2, 2), (2, 3), (3, 4), (3, 5)]
    res = []
    for k, n in grid:
        ms = [stream_metrics(sc["true_fault"], make_alert(sc, VARIANTS[FULL], k, n)[0], cfg) for _, _, sc in cache]
        res.append({"persist_k": k, "persist_n": n, "f1": np.mean([m["f1"] for m in ms]),
                    "far_per100": np.mean([m["far_per100"] for m in ms]),
                    "recall": np.mean([m["recall"] for m in ms])})
    table = pd.DataFrame(res)
    ok = table[table.far_per100 <= cfg.max_far_per100]
    best = (ok.sort_values(["f1", "far_per100"], ascending=[False, True]).iloc[0] if len(ok)
            else table.sort_values("far_per100").iloc[0])
    k, n = int(best.persist_k), int(best.persist_n)
    zres = []
    for zs in (2.0, 2.5, 3.0, 4.0, 5.0):
        accs = []
        for b, d, sc in cache:
            al, wa = make_alert(sc, VARIANTS[FULL], k, n)
            accs.append(rec_accuracy(b, d, sc, al, wa, zs))
        zres.append({"z_strong": zs, "rec_accuracy": float(np.nanmean(accs))})
    ztab = pd.DataFrame(zres)
    zbest = float(ztab.sort_values(["rec_accuracy", "z_strong"], ascending=[False, True]).iloc[0].z_strong)
    log.info("tuned: persistence %d-of-%d, z_strong %.1f", k, n, zbest)
    return {"persist_k": k, "persist_n": n, "z_strong": zbest,
            "persistence_grid": table.round(4).to_dict("records"),
            "z_strong_grid": ztab.round(4).to_dict("records"),
            "validation_seeds": list(cfg.val_seeds), "validation_severities": list(cfg.val_severities),
            "max_far_per100": cfg.max_far_per100}
