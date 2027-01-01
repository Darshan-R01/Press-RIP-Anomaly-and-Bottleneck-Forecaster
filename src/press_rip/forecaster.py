"""Queue-delay forecaster (Gradient Boosting) using only information known before the job ends."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

BASE_NUM = ["pages", "complexity", "tac", "est_ink_ml", "press_speed", "ink_temp"]
LAG_NUM = ["print_time_lag1", "print_time_roll3", "pages_lag1"]
QUEUE_NUM = BASE_NUM + LAG_NUM + ["rip_time_pred"]   # rip_time_pred = *expected* RIP time (fault-free)


def add_lag_features(d: pd.DataFrame) -> pd.DataFrame:
    o = d.copy()
    o["print_time_lag1"] = o["print_time"].shift(1)
    o["print_time_roll3"] = o["print_time"].shift(1).rolling(3, min_periods=1).mean()
    o["pages_lag1"] = o["pages"].shift(1)
    return o


class QueueForecaster:
    def __init__(self, n_estimators=200, learning_rate=0.05, max_depth=3, quantile=0.99,
                 cv_folds=5, seed=42):
        self.n_estimators, self.learning_rate, self.max_depth = n_estimators, learning_rate, max_depth
        self.quantile, self.cv_folds, self.seed = quantile, cv_folds, seed

    def _build(self):
        pre = ColumnTransformer([("num", "passthrough", QUEUE_NUM),
                                 ("cat", OneHotEncoder(handle_unknown="ignore"), ["substrate_type"])])
        gbr = GradientBoostingRegressor(n_estimators=self.n_estimators, learning_rate=self.learning_rate,
                                        max_depth=self.max_depth, subsample=0.8, random_state=self.seed)
        return Pipeline([("pre", pre), ("gbr", gbr)])

    def _X(self, d: pd.DataFrame) -> pd.DataFrame:
        o = add_lag_features(d)
        o[LAG_NUM] = o[LAG_NUM].fillna(self.fill_)
        return o[QUEUE_NUM + ["substrate_type"]]

    def fit(self, healthy: pd.DataFrame) -> QueueForecaster:
        """`healthy` must contain `rip_time_pred` (out-of-fold expected RIP time)."""
        self.fill_ = add_lag_features(healthy)[LAG_NUM].median()
        X, y = self._X(healthy), healthy["queue_delay"].to_numpy()
        cv = KFold(self.cv_folds, shuffle=True, random_state=self.seed)
        oof = cross_val_predict(self._build(), X, y, cv=cv)
        self.limit_ = float(np.quantile(y - oof, self.quantile))      # alert margin (s)
        self.mae_oof_ = float(np.mean(np.abs(y - oof)))
        self.oof_forecast_ = pd.Series(oof, index=healthy["job_id"].to_numpy())
        self.model_ = self._build().fit(X, y)
        return self

    def predict(self, d: pd.DataFrame) -> np.ndarray:
        return self.model_.predict(self._X(d))
