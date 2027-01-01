import numpy as np
import pytest

from press_rip.baseline import TARGETS
from press_rip.evaluate import FULL, VARIANTS, prf, stream_metrics
from press_rip.pipeline import analyze, fit_bundle, load_bundle, make_alert, save_bundle, score_stream


def test_fit_uses_only_healthy_window(df, cfg, bundle):
    """Corrupting every job after the healthy window must not change the fitted models."""
    bad = df.copy()
    bad.loc[400:, TARGETS] = bad.loc[400:, TARGETS] * 5 + 100
    b2 = fit_bundle(bad, cfg)
    assert b2.monitor.t2_limit_ == pytest.approx(bundle.monitor.t2_limit_)
    assert b2.forecaster.limit_ == pytest.approx(bundle.forecaster.limit_)
    for t in TARGETS:
        np.testing.assert_allclose(b2.baseline.models_[t]["ridge"].coef_,
                                   bundle.baseline.models_[t]["ridge"].coef_)


def test_fit_rejects_faulty_training_window(df, cfg):
    bad = df.copy(); bad.loc[10, "true_fault"] = "rip_bottleneck"
    with pytest.raises(ValueError, match="labelled faults"):
        fit_bundle(bad, cfg)


def test_detects_faults_with_low_false_alarms(df, cfg, bundle):
    res = analyze(bundle, df, in_sample=True)
    m = stream_metrics(res["true_fault"], res["alert"].to_numpy(), cfg)
    assert m["precision"] > 0.85 and m["recall"] > 0.85
    assert m["far_per100"] < 6
    for f in cfg.windows():
        assert m[f"recall_{f}"] > 0.7


def test_recommendations_match_fault_type(df, cfg, bundle):
    res = analyze(bundle, df)
    test = res[res.job_id >= 400]
    for fault, cat in (("rip_bottleneck", "rip"), ("magenta_head_fault", "nozzle"), ("delta_e_drift", "icc")):
        a = test[(test.true_fault == fault) & test.alert]
        assert (a.action_category == cat).mean() > 0.7, fault


def test_persistence_reduces_false_alerts(df, cfg, bundle):
    sc = score_stream(bundle, df)
    one = make_alert(sc, VARIANTS[FULL], 1, 1)[0]
    two = make_alert(sc, VARIANTS[FULL], 2, 3)[0]
    healthy = (sc.true_fault == "none").to_numpy() & (sc.job_id >= 400).to_numpy()
    assert two[healthy].sum() < one[healthy].sum()


def test_bundle_roundtrip_and_scoring_new_data(tmp_path, df, cfg, bundle):
    p = save_bundle(bundle, tmp_path / "b.joblib")
    loaded = load_bundle(p)
    new = df.iloc[440:560].drop(columns=["true_fault", "glitch"])      # unlabelled, RIP bottleneck inside
    a = analyze(loaded, new)
    assert len(a) == 120 and {"alert", "recommendation", "action_category"} <= set(a.columns)
    assert a.alert.sum() > 50


def test_prf_helper():
    p, r, f = prf([1, 1, 0, 0], [1, 0, 0, 0])
    assert (p, r) == (1.0, 0.5) and f == pytest.approx(2 / 3)
