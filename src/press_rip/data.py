"""Synthetic job-level dataset generation and input validation."""
from __future__ import annotations

import numpy as np
import pandas as pd

from press_rip.config import Config

SUBSTRATES = ["coated", "uncoated", "label_film"]
NUMERIC_INPUTS = ["pages", "complexity", "tac", "est_ink_ml", "press_speed", "ink_temp",
                  "p_c", "p_m", "p_y", "p_k", "nozzle_health", "delta_e",
                  "rip_time", "print_time", "queue_delay"]
REQUIRED = ["substrate_type"] + NUMERIC_INPUTS
RANGES = {"pages": (1, None), "complexity": (0, 1), "tac": (0, 400), "est_ink_ml": (0, None),
          "press_speed": (0, None), "nozzle_health": (0, 1), "delta_e": (0, None),
          "rip_time": (0, None), "print_time": (0, None), "queue_delay": (0, None)}
GLITCH_SD = [1.0, 1.0, 1.0, 1.0, 0.15, 1.3]       # p_c p_m p_y p_k delta_e rip_time


def generate_dataset(cfg: Config, seed: int | None = None, severity: float | None = None) -> pd.DataFrame:
    """Sequential job stream: healthy baseline, then three fault windows.

    `severity` scales every fault (1.0 = strong, 0.25 = subtle). Isolated benign
    glitches (label "none") are sprinkled in to mimic real nuisance events.
    """
    seed = cfg.seed if seed is None else seed
    sev = cfg.severity if severity is None else severity
    n = cfg.n_jobs
    win = cfg.windows()
    rng = np.random.default_rng(seed)

    sub = rng.choice(SUBSTRATES, size=n, p=[0.5, 0.3, 0.2])
    tac_rng = {"coated": (220, 320), "uncoated": (160, 260), "label_film": (180, 280)}
    tac = rng.uniform(np.array([tac_rng[s][0] for s in sub]), np.array([tac_rng[s][1] for s in sub]))
    pages = np.clip(rng.lognormal(4.2, 0.7, n), 5, 400).round().astype(int)
    complexity = np.clip(rng.beta(2.5, 3.5, n), 0.02, 0.98)

    s = pd.Series(sub)
    est_ink = (pages * (tac / 100) * 0.30 * s.map({"coated": 1.0, "uncoated": 1.25, "label_film": 0.8}).to_numpy()
               * (1 + rng.normal(0, 0.05, n)))

    ink_temp = np.empty(n)                                   # slow AR(1) drift = benign shift
    ink_temp[0] = 40.0
    for t in range(1, n):
        ink_temp[t] = 40 + 0.97 * (ink_temp[t - 1] - 40) + rng.normal(0, 0.35)

    base_speed = s.map({"coated": 110, "uncoated": 100, "label_film": 70}).to_numpy()
    press_speed = base_speed - 12 * complexity + rng.normal(0, 2.0, n)

    dt, ds, dtac = ink_temp - 40, (press_speed - 90) / 10, (tac - 250) / 50
    p_off = s.map({"coated": 0.0, "uncoated": -1.0, "label_film": 2.0}).to_numpy()
    p_base = {"p_c": 120, "p_m": 118, "p_y": 122, "p_k": 125}
    p_tac = {"p_c": 3.0, "p_m": 3.2, "p_y": 2.8, "p_k": 3.5}
    P = {c: p_base[c] + p_off + p_tac[c] * dtac + 1.5 * ds - 2.1 * dt + rng.normal(0, 0.8, n) for c in p_base}

    nozzle_health = np.clip(0.985 - 0.002 * np.abs(dt) + rng.normal(0, 0.004, n), 0, 1)
    de_off = s.map({"coated": 0.0, "uncoated": 0.5, "label_film": 0.25}).to_numpy()
    delta_e = np.clip(1.1 + 0.35 * dtac + de_off + 0.4 * complexity + 0.03 * dt + rng.normal(0, 0.12, n), 0.2, None)

    rip_load = pages * (0.6 + complexity) * tac / 250
    rip_extra = s.map({"coated": 0.0, "uncoated": 0.0, "label_film": 1.5}).to_numpy()
    rip_time = 4 + rip_extra + 0.08 * rip_load * (1 + rng.normal(0, 0.04, n)) + rng.normal(0, 1.0, n)
    print_time = 10 + 0.35 * pages * (100 / press_speed) * (1 + rng.normal(0, 0.03, n))

    true_fault = np.array(["none"] * n, dtype=object)

    a, b = win["rip_bottleneck"]; w = slice(a, b + 1); m = b - a + 1
    u = rng.uniform(2.5, 3.5, m)
    rip_time[w] = rip_time[w] * (1 + sev * (u - 1)) + 5 * sev
    true_fault[w] = "rip_bottleneck"

    a, b = win["magenta_head_fault"]; w = slice(a, b + 1); m = b - a + 1
    ramp = np.linspace(0.5, 1.0, m) + rng.normal(0, 0.05, m)
    nozzle_health[w] = np.clip(nozzle_health[w] - 0.12 * ramp * sev, 0, 1)
    P["p_m"][w] += 5.0 * ramp * sev
    delta_e[w] += 0.9 * ramp * sev
    true_fault[w] = "magenta_head_fault"

    a, b = win["delta_e_drift"]; w = slice(a, b + 1); m = b - a + 1
    delta_e[w] += np.linspace(0.0, 3.0, m) * sev
    true_fault[w] = "delta_e_drift"

    glitch = np.zeros(n, dtype=int)
    if cfg.glitch_rate > 0:
        idx = np.where((rng.random(n) < cfg.glitch_rate) & (true_fault == "none"))[0]
        ch = rng.integers(0, 6, len(idx))
        mag = rng.uniform(3.5, 5.0, len(idx)) * rng.choice([-1, 1], len(idx))
        keys = ["p_c", "p_m", "p_y", "p_k"]
        for i, c, g in zip(idx, ch, mag):
            if c < 4:
                P[keys[c]][i] += g * GLITCH_SD[c]
            elif c == 4:
                delta_e[i] = max(0.2, delta_e[i] + g * GLITCH_SD[4])
            else:
                rip_time[i] = max(0.5, rip_time[i] + g * GLITCH_SD[5])
            glitch[i] = 1

    queue = np.zeros(n)
    for t in range(n):
        prev_q = queue[t - 1] if t else 0.0
        prev_pt = print_time[t - 1] if t else 0.0
        queue[t] = max(0.0, 0.5 * prev_q + 0.8 * rip_time[t] - 0.15 * prev_pt + 3 + rng.normal(0, 1.2))

    return pd.DataFrame({
        "job_id": np.arange(n), "pages": pages, "complexity": complexity, "tac": tac,
        "substrate_type": sub, "est_ink_ml": est_ink, "press_speed": press_speed, "ink_temp": ink_temp,
        "p_c": P["p_c"], "p_m": P["p_m"], "p_y": P["p_y"], "p_k": P["p_k"],
        "nozzle_health": nozzle_health, "delta_e": delta_e,
        "rip_time": rip_time, "print_time": print_time, "queue_delay": queue,
        "true_fault": true_fault, "glitch": glitch,
    }).round(4)


def validate_input(df: pd.DataFrame) -> pd.DataFrame:
    """Return a checked copy of `df` or raise ValueError with a clear message."""
    if not isinstance(df, pd.DataFrame) or df.empty:
        raise ValueError("Input must be a non-empty DataFrame")
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    d = df.copy()
    if "job_id" not in d.columns:
        d["job_id"] = np.arange(len(d))
    for c in NUMERIC_INPUTS:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    bad_nan = {c: int(d[c].isna().sum()) for c in REQUIRED if d[c].isna().any()}
    if bad_nan:
        raise ValueError(f"Missing / non-numeric values found: {bad_nan}")
    bad_sub = sorted(set(d["substrate_type"]) - set(SUBSTRATES))
    if bad_sub:
        raise ValueError(f"Unknown substrate_type values {bad_sub}; expected {SUBSTRATES}")
    for c, (lo, hi) in RANGES.items():
        if (lo is not None and (d[c] < lo).any()) or (hi is not None and (d[c] > hi).any()):
            raise ValueError(f"Column '{c}' has values outside [{lo}, {hi}]")
    if d["job_id"].duplicated().any():
        raise ValueError("job_id must be unique")
    return d
