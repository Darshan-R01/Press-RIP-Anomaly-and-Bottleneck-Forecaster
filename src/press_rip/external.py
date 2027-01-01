"""Optional evaluation on external CSVs (auto-detected columns, optional label column)."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.metrics import precision_recall_fscore_support
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

LABEL_NAMES = {"anomaly", "is_anomaly", "fault", "is_fault", "label", "faulty", "target", "failure",
               "machine_failure", "anomaly_label"}


def _prf(y, p) -> dict:
    a, b, c, _ = precision_recall_fscore_support(y, p, average="binary", zero_division=0)
    return {"precision": round(float(a), 4), "recall": round(float(b), 4), "f1": round(float(c), 4)}


def _label_col(df):
    for c in df.columns:
        if c.lower() in LABEL_NAMES and df[c].dropna().nunique() <= 2:
            return c
    return None


def find_file(name: str, data_dir: str | Path) -> Path | None:
    for d in (Path(data_dir), Path.cwd() / "data", Path.cwd()):
        if (d / name).is_file():
            return d / name
    return None


def evaluate_delta_e(path, plot_path=None, flag_z: float = 3.0):
    """Delta E colour accuracy: summary stats + residual outlier check vs a Ridge baseline."""
    if path is None:
        return None
    df = pd.read_csv(path)
    norm = {c: c.lower().replace("_", "").replace(" ", "").replace("*", "") for c in df.columns}
    de = next((c for c, n in norm.items() if n.startswith("deltae") or n in ("de", "de00", "de2000")), None)
    if de is None:
        return {"file": Path(path).name, "status": "no Delta E column found", "columns": list(df.columns)}
    vals = pd.to_numeric(df[de], errors="coerce").dropna()
    res = {"file": Path(path).name, "delta_e_column": de, "n": len(vals),
           "mean": round(float(vals.mean()), 4), "p95": round(float(vals.quantile(0.95)), 4),
           "share_gt_2_(visible)": round(float((vals > 2).mean()), 4),
           "share_gt_5_(unacceptable)": round(float((vals > 5).mean()), 4)}
    lab = _label_col(df)
    feats = [c for c in df.select_dtypes("number").columns if c not in (de, lab)]
    z = flag = None
    sub = df[feats + [de]].apply(pd.to_numeric, errors="coerce").dropna() if feats else pd.DataFrame()
    if feats and len(sub) >= 50:
        k = min(max(int(0.3 * len(sub)), 20), len(sub) - 1)
        mdl = Pipeline([("s", StandardScaler()), ("r", Ridge(alpha=1.0))]).fit(sub[feats].iloc[:k], sub[de].iloc[:k])
        resid = sub[de] - mdl.predict(sub[feats])
        z = ((resid - resid.iloc[:k].mean()) / (resid.iloc[:k].std() + 1e-9)).to_numpy()
        flag = np.abs(z) > flag_z
        res["baseline_residual_flag_rate"] = round(float(flag.mean()), 4)
        if lab is not None:
            res["vs_label"] = _prf(df.loc[sub.index, lab].astype(int).to_numpy(), flag.astype(int))
    if plot_path is not None:
        fig, ax = plt.subplots(1, 2 if z is not None else 1, figsize=(13, 4.5), squeeze=False)
        ax = ax[0]
        ax[0].hist(vals, bins=40, color="#2a9d8f")
        ax[0].axvline(2, color="orange", ls="--", label="ΔE 2 (visible)")
        ax[0].axvline(5, color="crimson", ls="--", label="ΔE 5 (unacceptable)")
        ax[0].set(title=f"Delta E distribution ({res['file']})", xlabel=de, ylabel="count")
        ax[0].legend()
        if z is not None:
            ax[1].plot(z, lw=0.7, color="#264653")
            for s in (flag_z, -flag_z):
                ax[1].axhline(s, color="crimson", ls="--")
            ax[1].scatter(np.where(flag)[0], z[flag], s=8, color="crimson", label=f"flagged |z|>{flag_z:g}")
            ax[1].set(title="Baseline-residual z-score (baseline = first 30% rows)", xlabel="row")
            ax[1].legend()
        fig.tight_layout(); fig.savefig(plot_path, dpi=130); plt.close(fig)
        res["plot"] = Path(plot_path).name
    return res


def evaluate_multisensor(path, plot_path=None, seed: int = 42):
    """Multi-sensor telemetry: PCA T2 / Q fitted on the first 60% of healthy rows, scored on the rest."""
    if path is None:
        return None
    df = pd.read_csv(path)
    lab = _label_col(df)
    num = [c for c in df.select_dtypes("number").columns if c != lab and df[c].nunique() > 1]
    if len(num) < 2:
        return {"file": Path(path).name, "status": "fewer than 2 usable numeric sensor columns"}
    X = df[num].fillna(df[num].median())
    cut = int(0.6 * len(X))
    train = X.iloc[:cut]
    if lab is not None:
        train = train[df[lab].iloc[:cut].astype(int).to_numpy() == 0]
    if len(train) < 20:
        return {"file": Path(path).name, "status": "not enough healthy rows to fit"}
    sc = StandardScaler().fit(train)
    Zall, Ztr = sc.transform(X), sc.transform(train)
    pca = PCA(n_components=min(3, len(num) - 1), random_state=seed).fit(Ztr)

    def stats(Z):
        s = pca.transform(Z)
        return np.sum(s ** 2 / pca.explained_variance_, axis=1), np.sum((Z - pca.inverse_transform(s)) ** 2, axis=1)

    t2_tr, q_tr = stats(Ztr)
    t2, q = stats(Zall)
    t2_thr, q_thr = np.percentile(t2_tr, 99), np.percentile(q_tr, 99)
    flag = (t2 > t2_thr) | (q > q_thr)
    res = {"file": Path(path).name, "sensors": num, "n": len(X), "healthy_fit_rows": len(train),
           "flag_rate_eval_part": round(float(flag[cut:].mean()), 4)}
    if lab is not None:
        res["vs_label_eval_part"] = _prf(df[lab].astype(int).to_numpy()[cut:], flag[cut:].astype(int))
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
        ax[0].set_title(f"Multi-sensor monitoring ({res['file']}), fit on rows before the dotted line")
        ax[1].set_xlabel("row")
        fig.tight_layout(); fig.savefig(plot_path, dpi=130); plt.close(fig)
        res["plot"] = Path(plot_path).name
    return res
