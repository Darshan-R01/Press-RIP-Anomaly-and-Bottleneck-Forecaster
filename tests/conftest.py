import pytest

from press_rip.config import Config
from press_rip.data import generate_dataset
from press_rip.pipeline import fit_bundle


@pytest.fixture(scope="session")
def cfg():
    return Config(gbr_estimators=60, iforest_estimators=60)


@pytest.fixture(scope="session")
def df(cfg):
    return generate_dataset(cfg)


@pytest.fixture(scope="session")
def bundle(df, cfg):
    return fit_bundle(df, cfg)
