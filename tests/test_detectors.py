import numpy as np

from press_rip.detectors import cusum, persist


def test_persist_k_of_n():
    raw = np.array([0, 1, 0, 0, 1, 1, 0, 0, 0])
    assert persist(raw, 1, 1).tolist() == raw.astype(bool).tolist()
    out = persist(raw, 2, 3)
    assert not out[1] and out[5] and not out[4]         # needs 2 hits in the window
    assert out[6]                                        # window still holds both hits


def test_persist_is_causal():
    raw = np.zeros(10, bool); raw[5] = True
    assert not persist(raw, 1, 3)[:5].any()


def test_cusum_detects_shift_and_clears():
    rng = np.random.default_rng(0)
    z = rng.normal(0, 1, (300, 1)); z[100:160] += 2.0
    s = cusum(z, k=0.5, h=8.0)[:, 0]
    assert s[:100].max() < 8.0                           # quiet on in-control data
    assert s[100:160].max() >= 8.0                       # catches a 2-sigma shift
    assert s[200:].max() < 8.0                           # alarm clears after the shift ends


def test_cusum_upper_only():
    z = -3 * np.ones((50, 2))
    out = cusum(z, upper_only=[False, True])
    assert out[-1, 0] > 0 and out[-1, 1] == 0
