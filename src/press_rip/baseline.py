"""Ridge baselines on the healthy window with out-of-fold (honest) predictions."""
from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGETS = ["p_c", "p_m", "p_y", "p_k", "delta_e", "rip_time"]
RES_COLS = [f"{t}_res" for t in TARGETS]
PRESS_FEATS = ["tac", "press_speed", "ink_temp", "complexity", "est_ink_ml"]
RIP_FEATS = ["pages", "complexity", "tac", "est_ink_ml", "rip_load"]


def _features(target: str) -> list[str]:
    return RIP_FEATS if target == "rip_time" else PRESS_FEATS


def make_ridge(num_cols: list[str], alpha: float) -> Pipeline:
    pre = ColumnTransformer([
        ("num", StandardScaler(), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), ["substrate_type"]),
    ])
    return Pipeline([("pre", pre), ("ridge", Ridge(alpha=alpha))])


class BaselineModels:
    """One Ridge model per target; fitted on healthy jobs only."""

    def __init__(self, alpha: float = 1.0, cv_folds: int = 5, seed: int = 42):
        self.alpha, self.cv_folds, self.seed = alpha, cv_folds, seed

    def fit(self, healthy: pd.DataFrame) -> BaselineModels:
        self.models_, oof = {}, {}
        cv = KFold(n_splits=self.cv_folds, shuffle=True, random_state=self.seed)
        for t in TARGETS:
            cols = _features(t) + ["substrate_type"]
            X, y = healthy[cols], healthy[t]
            oof[f"{t}_pred"] = cross_val_predict(make_ridge(_features(t), self.alpha), X, y, cv=cv)
            self.models_[t] = make_ridge(_features(t), self.alpha).fit(X, y)
        self.oof_pred_ = pd.DataFrame(oof, index=healthy["job_id"].to_numpy())
        return self

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        out = {f"{t}_pred": self.models_[t].predict(df[_features(t) + ["substrate_type"]]) for t in TARGETS}
        return pd.DataFrame(out, index=df.index)
