import numpy as np
import pandas as pd
import pytest

from press_rip.data import REQUIRED, generate_dataset, validate_input


def test_shape_and_windows(df, cfg):
    assert len(df) == 1500 and df.job_id.is_unique
    assert (df.loc[:399, "true_fault"] == "none").all()
    for name, (a, b) in cfg.windows().items():
        assert (df.loc[a:b, "true_fault"] == name).all()
    assert set(df.substrate_type) == {"coated", "uncoated", "label_film"}


def test_reproducible(cfg):
    a, b = generate_dataset(cfg, seed=7), generate_dataset(cfg, seed=7)
    pd.testing.assert_frame_equal(a, b)
    assert not a.equals(generate_dataset(cfg, seed=8))


def test_severity_scales_faults(cfg):
    strong, weak = generate_dataset(cfg, 3, 1.0), generate_dataset(cfg, 3, 0.25)
    assert strong.loc[450:539, "rip_time"].mean() > weak.loc[450:539, "rip_time"].mean()
    pd.testing.assert_frame_equal(strong.iloc[:400], weak.iloc[:400])   # healthy window unaffected


@pytest.mark.parametrize("break_fn,msg", [
    (lambda d: d.drop(columns=["tac"]), "Missing required columns"),
    (lambda d: d.assign(substrate_type="glass"), "Unknown substrate_type"),
    (lambda d: d.assign(tac=np.where(d.index == 0, np.nan, d.tac)), "Missing / non-numeric"),
    (lambda d: d.assign(nozzle_health=2.0), "outside"),
    (lambda d: d.assign(job_id=0), "unique"),
])
def test_validation_errors(df, break_fn, msg):
    with pytest.raises(ValueError, match=msg):
        validate_input(break_fn(df.copy()))


def test_validation_accepts_minimal_columns(df):
    out = validate_input(df[REQUIRED])
    assert "job_id" in out
