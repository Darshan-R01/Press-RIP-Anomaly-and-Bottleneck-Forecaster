"""Command line interface: generate | train | score | evaluate | run."""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import pandas as pd

from press_rip import __version__
from press_rip.config import Config
from press_rip.data import generate_dataset
from press_rip.evaluate import FULL, benchmark, summarize, tune
from press_rip.external import evaluate_delta_e, evaluate_multisensor, find_file
from press_rip.pipeline import analyze, fit_bundle, load_bundle, save_bundle
from press_rip.report import build_dashboard, plot_actions, plot_main, plot_severity, plot_variants

log = logging.getLogger("press_rip")


def _cfg(args) -> Config:
    cfg = Config.from_yaml(args.config)
    if getattr(args, "seed", None) is not None:
        cfg = cfg.with_(seed=args.seed)
    return cfg


def cmd_generate(args):
    cfg = _cfg(args)
    df = generate_dataset(cfg, severity=args.severity)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    log.info("wrote %d jobs to %s", len(df), args.out)


def cmd_train(args):
    cfg = _cfg(args)
    df = pd.read_csv(args.data) if args.data else generate_dataset(cfg)
    path = save_bundle(fit_bundle(df, cfg), Path(args.model_dir) / "bundle.joblib")
    log.info("model saved to %s", path)


def cmd_score(args):
    bundle = load_bundle(args.model)
    res = analyze(bundle, pd.read_csv(args.input), in_sample=False)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(args.out, index=False)
    n = int(res["alert"].sum())
    log.info("scored %d jobs -> %d alerts, %d watch (%s)", len(res), n, int(res["watch"].sum()), args.out)
    for r in res[res["alert"]].head(args.show).itertuples():
        print(f"job {r.job_id}: [{r.severity}] {r.recommendation}")


def cmd_evaluate(args):
    cfg = _cfg(args)
    seeds = list(range(cfg.eval_seed_start, cfg.eval_seed_start + args.seeds))
    raw = benchmark(cfg, seeds, cfg.severities)
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    raw.to_csv(out / "benchmark_raw.csv", index=False)
    summarize(raw).to_csv(out / "benchmark_summary.csv", index=False)
    print(summarize(raw)[["severity", "variant", "precision_mean", "recall_mean", "f1_mean", "far_per100_mean"]]
          .round(3).to_string(index=False))


def cmd_run(args):
    cfg = _cfg(args)
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    model_dir = Path(args.model_dir)

    log.info("1/6 tuning persistence and decision thresholds on validation streams")
    tuning = tune(cfg)
    cfg = cfg.with_(persist_k=tuning["persist_k"], persist_n=tuning["persist_n"], z_strong=tuning["z_strong"])
    cfg.to_yaml(out / "config_tuned.yaml")

    log.info("2/6 reference stream (seed %d): fit, score, decide", cfg.seed)
    df = generate_dataset(cfg)
    df.to_csv(out / "press_rip_telemetry.csv", index=False)
    bundle = fit_bundle(df, cfg)
    save_bundle(bundle, model_dir / "bundle.joblib")
    res = analyze(bundle, df, in_sample=True)
    res.to_csv(out / "press_rip_decisions.csv", index=False)
    plot_main(res, bundle, cfg, out / "press_rip_report.png")
    ct = plot_actions(res, cfg, out / "press_rip_actions.png")
    ct.to_csv(out / "action_by_fault.csv")

    log.info("3/6 multi-seed benchmark (%d seeds x %d severities)", args.seeds, len(cfg.severities))
    seeds = list(range(cfg.eval_seed_start, cfg.eval_seed_start + args.seeds))
    raw = benchmark(cfg, seeds, cfg.severities)
    summary = summarize(raw)
    raw.to_csv(out / "benchmark_raw.csv", index=False)
    summary.to_csv(out / "benchmark_summary.csv", index=False)
    plot_variants(summary, out / "benchmark_variants.png", severity=1.0)
    plot_severity(summary, out / "benchmark_severity.png")

    log.info("4/6 optional external datasets")
    data_dir = args.data_dir
    ext = {"delta_e": evaluate_delta_e(find_file("synthetic_data.csv", data_dir), out / "external_delta_e.png"),
           "multisensor": evaluate_multisensor(find_file("equipment_monitoring.csv", data_dir),
                                               out / "external_multisensor.png", cfg.seed)}

    log.info("5/6 metrics and dashboard")
    test = res[res["job_id"] >= cfg.test_start]
    samples = []
    for f in cfg.windows():
        s = test[(test.true_fault == f) & test.alert]
        if len(s):
            for r in s.iloc[sorted({0, len(s) // 2, len(s) - 1})].itertuples():
                samples.append({"fault": f, "job": r.job_id, "severity": r.severity, "action": r.action_category,
                                "recommendation": r.recommendation})
    samples = pd.DataFrame(samples)
    full = summary[summary.variant == FULL].set_index("severity")
    metrics = {
        "version": __version__, "reference_seed": cfg.seed,
        "test_window": f"{cfg.test_start}..{cfg.n_jobs - 1}",
        "config_tuned": {"persist_k": cfg.persist_k, "persist_n": cfg.persist_n, "z_strong": cfg.z_strong},
        "limits": {"T2": round(bundle.monitor.t2_limit_, 3), "Q": round(bundle.monitor.q_limit_, 3),
                   "queue_margin_s": round(bundle.forecaster.limit_, 3),
                   "queue_mae_healthy_oof_s": round(bundle.forecaster.mae_oof_, 3)},
        "benchmark_full_system": {str(s): {k: round(float(v), 4) for k, v in row.items() if k != "variant"}
                                  for s, row in full.iterrows()},
        "external_hooks": ext, "tuning": tuning,
    }
    (out / "press_rip_metrics.json").write_text(json.dumps(metrics, indent=2, default=str))
    build_dashboard(out, metrics, summary, ct, samples)
    log.info("6/6 done -> %s", (out / "dashboard.html").resolve())
    print(summary[summary.variant == FULL][["severity", "precision_mean", "recall_mean", "f1_mean", "f1_ci95",
                                           "far_per100_mean", "rec_accuracy_mean"]].round(3).to_string(index=False))


def main(argv=None) -> int:
    p = argparse.ArgumentParser("press-rip", description="Press & RIP anomaly + bottleneck forecaster")
    p.add_argument("--version", action="version", version=__version__)
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp):
        sp.add_argument("--config", default=None, help="YAML config (see configs/default.yaml)")
        sp.add_argument("--seed", type=int, default=None)

    g = sub.add_parser("generate", help="write a synthetic job stream"); common(g)
    g.add_argument("--out", default="data/press_rip_telemetry.csv")
    g.add_argument("--severity", type=float, default=None); g.set_defaults(fn=cmd_generate)

    t = sub.add_parser("train", help="fit models on the healthy window and save a bundle"); common(t)
    t.add_argument("--data", default=None, help="job CSV (default: generate synthetic)")
    t.add_argument("--model-dir", default="models"); t.set_defaults(fn=cmd_train)

    s = sub.add_parser("score", help="score a job CSV with a saved model"); common(s)
    s.add_argument("--model", default="models/bundle.joblib"); s.add_argument("--input", required=True)
    s.add_argument("--out", default="results/scored.csv"); s.add_argument("--show", type=int, default=5)
    s.set_defaults(fn=cmd_score)

    e = sub.add_parser("evaluate", help="multi-seed benchmark only"); common(e)
    e.add_argument("--seeds", type=int, default=None); e.add_argument("--out-dir", default="results")
    e.set_defaults(fn=cmd_evaluate)

    r = sub.add_parser("run", help="tune, train, evaluate, report (everything)"); common(r)
    r.add_argument("--seeds", type=int, default=None); r.add_argument("--data-dir", default="data")
    r.add_argument("--out-dir", default="results"); r.add_argument("--model-dir", default="models")
    r.set_defaults(fn=cmd_run)

    args = p.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    if getattr(args, "seeds", 0) is None:
        args.seeds = Config.from_yaml(args.config).eval_seeds
    try:
        args.fn(args)
    except (ValueError, FileNotFoundError) as exc:
        log.error("%s", exc)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
