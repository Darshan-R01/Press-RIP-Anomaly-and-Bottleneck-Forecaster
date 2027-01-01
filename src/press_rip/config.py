"""Central configuration (dataclass, loadable from YAML)."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path

import yaml


def _default_windows() -> dict:
    return {
        "rip_bottleneck": (450, 539),
        "magenta_head_fault": (850, 959),
        "delta_e_drift": (1220, 1359),
    }


@dataclass
class Config:
    # --- data ---------------------------------------------------------------
    seed: int = 42
    n_jobs: int = 1500
    healthy_end: int = 400            # healthy / training window = jobs 0..healthy_end-1
    test_start: int = 400             # test window = jobs test_start..n_jobs-1
    severity: float = 1.0             # 1.0 = strong faults, <1 = subtler faults
    glitch_rate: float = 0.01         # isolated benign spikes (nuisance events)
    fault_windows: dict = field(default_factory=_default_windows)

    # --- baseline / detectors ---------------------------------------------------
    ridge_alpha: float = 1.0
    cv_folds: int = 5                 # out-of-fold residuals => honest healthy limits
    pca_components: int = 3
    limit_quantile: float = 0.99      # T2 / Q limit on out-of-fold healthy residuals
    iforest_contamination: float = 0.05
    iforest_estimators: int = 200
    iforest_in_alarm: bool = False    # Isolation Forest only raises "watch" by default
    cusum_k: float = 0.5              # reference value (in sigma)
    cusum_h: float = 8.0              # decision interval (in sigma)
    cusum_cap: float = 1.1            # statistic capped at cap*h => short alarm tail after a fault
    z_clip: float = 5.0               # winsorise z before CUSUM so alarms clear after a fault

    # --- queue forecaster -------------------------------------------------------
    gbr_estimators: int = 200
    gbr_learning_rate: float = 0.05
    gbr_max_depth: int = 3
    queue_quantile: float = 0.99

    # --- alerting / decisions (tuned on validation streams, see `tune`) ---------------
    persist_k: int = 2                # alert if >= k raw alarms in the last n jobs
    persist_n: int = 3
    z_strong: float = 3.0             # |z| that counts as a dominant deviation
    high_ink_quantile: float = 0.75

    # --- evaluation -------------------------------------------------------------
    max_far_per100: float = 2.0       # false alerts per 100 healthy jobs allowed when tuning
    eval_seeds: int = 15
    eval_seed_start: int = 200
    severities: tuple = (1.0, 0.5, 0.25, 0.1)
    val_seeds: tuple = (1001, 1002, 1003, 1004, 1005)
    val_severities: tuple = (1.0, 0.5)

    def windows(self) -> dict:
        return {k: (int(v[0]), int(v[1])) for k, v in self.fault_windows.items()}

    def to_dict(self) -> dict:
        d = asdict(self)
        d["fault_windows"] = {k: list(v) for k, v in self.windows().items()}
        return d

    def with_(self, **kw) -> Config:
        return replace(self, **kw)

    @classmethod
    def from_dict(cls, d: dict) -> Config:
        known = {f.name for f in fields(cls)}
        bad = set(d) - known
        if bad:
            raise ValueError(f"Unknown config keys: {sorted(bad)}")
        d = dict(d)
        for key in ("severities", "val_seeds", "val_severities"):
            if key in d:
                d[key] = tuple(d[key])
        return cls(**d)

    @classmethod
    def from_yaml(cls, path: str | Path | None) -> Config:
        if path is None:
            return cls()
        return cls.from_dict(yaml.safe_load(Path(path).read_text()) or {})

    def to_yaml(self, path: str | Path) -> None:
        Path(path).write_text(yaml.safe_dump(self.to_dict(), sort_keys=False))
