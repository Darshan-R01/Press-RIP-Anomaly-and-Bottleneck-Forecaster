"""Charts and the self-contained HTML dashboard."""
from __future__ import annotations

import base64
import json
from html import escape
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

from press_rip.config import Config
from press_rip.evaluate import B_RES, B_ROLL, FULL, NO_PERSIST, VARIANTS

FAULT_COLORS = {"rip_bottleneck": "#f4a261", "magenta_head_fault": "#e76f9a", "delta_e_drift": "#6c9bd2"}


def plot_main(res: pd.DataFrame, bundle, cfg: Config, path) -> None:
    x = res["job_id"].to_numpy()
    fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True)
    for ax in axes:
        for name, (a, b) in cfg.windows().items():
            ax.axvspan(a, b, color=FAULT_COLORS[name], alpha=0.22, lw=0)
        ax.axvline(cfg.healthy_end, color="k", ls=":", lw=1)
        ax.grid(alpha=0.25)
    for ax, col, lim, c, lab in ((axes[0], "T2", bundle.monitor.t2_limit_, "#264653", "Hotelling T²"),
                                 (axes[1], "Q", bundle.monitor.q_limit_, "#2a9d8f", "Q-residual (SPE)")):
        ax.semilogy(x, res[col] + 1e-3, lw=0.8, color=c)
        ax.axhline(lim, color="crimson", ls="--", lw=1.2, label="99th pct limit (out-of-fold healthy)")
        ax.set_ylabel(lab); ax.legend(loc="upper left")
    axes[0].set_title("Press & RIP Anomaly + Bottleneck Forecaster")
    al = res["alert"].to_numpy()
    axes[1].plot(x[al], np.full(al.sum(), 1.0), "|", color="crimson", ms=8, transform=axes[1].get_xaxis_transform(),
                 label="persistent alert")
    axes[1].legend(loc="upper left")
    axes[2].plot(x, res["queue_delay"], lw=0.9, color="#333333", label="actual queue_delay")
    axes[2].plot(x, res["queue_forecast"], lw=0.9, color="#e76f51", label="GBR forecast (healthy-trained)")
    axes[2].plot(x, res["queue_forecast"] + bundle.forecaster.limit_, lw=0.7, color="#e76f51", ls="--", alpha=0.7,
                 label="forecast + alert margin")
    axes[2].set_ylabel("queue_delay (s)"); axes[2].set_xlabel("job index")
    h, l = axes[2].get_legend_handles_labels()
    h += [Patch(color=c, alpha=0.4) for c in FAULT_COLORS.values()]
    l += list(FAULT_COLORS)
    axes[2].legend(h, l, loc="upper right", ncol=3, fontsize=8)
    fig.tight_layout(); fig.savefig(path, dpi=140); plt.close(fig)


def plot_actions(res: pd.DataFrame, cfg: Config, path) -> pd.DataFrame:
    t = res[res["job_id"] >= cfg.test_start]
    ct = pd.crosstab(t["true_fault"], t["action_category"])
    ax = ct.plot(kind="bar", stacked=True, figsize=(9, 4.5), rot=0, colormap="Set2")
    ax.set(title="Recommended action category by true fault (test window)", ylabel="jobs")
    ax.figure.tight_layout(); ax.figure.savefig(path, dpi=130); plt.close(ax.figure)
    return ct


def plot_variants(summary: pd.DataFrame, path, severity=1.0) -> None:
    s = summary[summary.severity == severity]
    order = list(VARIANTS) + [NO_PERSIST, B_RES, B_ROLL]
    s = s.set_index("variant").loc[[v for v in order if v in set(s.variant)]]
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.8))
    cols = ["#2a9d8f" if v == FULL else ("#999999" if v.startswith("Baseline") else "#6c9bd2") for v in s.index]
    ax[0].barh(s.index, s["f1_mean"], xerr=s["f1_ci95"], color=cols)
    ax[0].set(title=f"F1 on test window (severity {severity:g}, mean ± 95% CI)", xlim=(0, 1))
    ax[1].barh(s.index, s["far_per100_mean"], xerr=s["far_per100_ci95"], color=cols)
    ax[1].set(title="False alerts per 100 healthy jobs (lower is better)")
    ax[1].set_yticklabels([])
    for a in ax:
        a.invert_yaxis(); a.grid(axis="x", alpha=0.3)
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def plot_severity(summary: pd.DataFrame, path) -> None:
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    for v, c in ((FULL, "#2a9d8f"), ("T2 + Q", "#6c9bd2"), (B_RES, "#f4a261"), (B_ROLL, "#999999")):
        s = summary[summary.variant == v].sort_values("severity")
        ax[0].errorbar(s.severity, s.f1_mean, yerr=s.f1_ci95, marker="o", color=c, label=v, capsize=3)
        ax[1].errorbar(s.severity, s.far_per100_mean, yerr=s.far_per100_ci95, marker="o", color=c, label=v, capsize=3)
    ax[0].set(title="F1 vs fault severity (1.0 = strong, 0.25 = subtle)", xlabel="severity", ylim=(0, 1))
    ax[1].set(title="False alerts per 100 healthy jobs", xlabel="severity")
    ax[0].legend(fontsize=8)
    for a in ax:
        a.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def _img(out: Path, name: str) -> str:
    p = out / name
    if not p.exists():
        return ""
    return f'<img alt="{name}" src="data:image/png;base64,{base64.b64encode(p.read_bytes()).decode()}">'


def build_dashboard(out: Path, metrics: dict, summary: pd.DataFrame, ct: pd.DataFrame, samples: pd.DataFrame) -> None:
    full1 = summary[(summary.variant == FULL) & (summary.severity == 1.0)].iloc[0]
    kpi = "".join(f'<div class="k"><span>{n}</span><b>{full1[c + "_mean"]:.3f}</b><small>±{full1[c + "_ci95"]:.3f}</small></div>'
                  for n, c in (("Precision", "precision"), ("Recall", "recall"), ("F1", "f1")))
    kpi += (f'<div class="k"><span>False alerts / 100 healthy</span><b>{full1["far_per100_mean"]:.2f}</b>'
            f'<small>±{full1["far_per100_ci95"]:.2f}</small></div>')
    show = ["severity", "variant", "precision_mean", "recall_mean", "f1_mean", "f1_ci95", "far_per100_mean",
            "delay_delta_e_drift_mean", "n_seeds"]
    tbl = summary[show].round(3).to_html(index=False)
    ext_html = ""
    for key, title, png in (("delta_e", "External: Delta E (synthetic_data.csv)", "external_delta_e.png"),
                            ("multisensor", "External: multi-sensor (equipment_monitoring.csv)", "external_multisensor.png")):
        r = metrics.get("external_hooks", {}).get(key)
        ext_html += (f"<h2>{title}</h2>" + ("<p class=n>File not found - put it in <code>data/</code> and re-run.</p>"
                     if r is None else f"<pre>{escape(json.dumps(r, indent=2))}</pre>{_img(out, png)}"))
    css = ("body{font:15px system-ui;max-width:1200px;margin:24px auto;padding:0 16px;background:#fff;color:#222}"
           "img{max-width:100%}h1,h2{margin:.9em 0 .3em}.kp{display:flex;gap:14px;flex-wrap:wrap}"
           ".k{border:1px solid #ddd;border-radius:10px;padding:10px 20px}.k span{display:block;color:#666;font-size:12px}"
           ".k b{font-size:26px}.k small{color:#888;margin-left:6px}table{border-collapse:collapse;font-size:13px}"
           "td,th{border:1px solid #ddd;padding:4px 8px;text-align:left}pre{background:#f5f5f5;padding:10px;overflow:auto}"
           ".n{color:#777}@media(prefers-color-scheme:dark){body{background:#161616;color:#ddd}pre{background:#222}"
           "td,th,.k{border-color:#444}}")
    cfg = metrics["config_tuned"]
    html = (f"<!doctype html><meta charset=utf-8><meta name=viewport content='width=device-width,initial-scale=1'>"
            f"<title>Press &amp; RIP Dashboard</title><style>{css}</style>"
            f"<h1>Press &amp; RIP Anomaly + Bottleneck Forecaster</h1>"
            f"<p class=n>Mean ± 95% CI over {int(full1.n_seeds)} independent synthetic streams, test window jobs "
            f"{metrics['test_window']}. Persistence {cfg['persist_k']}-of-{cfg['persist_n']}, z_strong {cfg['z_strong']}.</p>"
            f"<div class=kp>{kpi}</div><h2>Monitoring report (reference stream, seed {metrics['reference_seed']})</h2>"
            f"{_img(out, 'press_rip_report.png')}"
            f"<h2>Ablation and baselines (severity 1.0)</h2>{_img(out, 'benchmark_variants.png')}"
            f"<h2>Robustness to subtler faults</h2>{_img(out, 'benchmark_severity.png')}"
            f"<h2>Benchmark table</h2>{tbl}"
            f"<h2>Recommended action by true fault (reference stream)</h2>{_img(out, 'press_rip_actions.png')}{ct.to_html()}"
            f"<h2>Sample recommendations</h2>{samples.to_html(index=False)}{ext_html}"
            f"<h2>Tuning (validation streams)</h2><pre>{escape(json.dumps(metrics['tuning'], indent=2))}</pre>")
    (out / "dashboard.html").write_text(html)
