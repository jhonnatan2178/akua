import numpy as np
import pytest

from akua_global.bands import convolve
from akua_global.lagoon import SETS, load
from akua_global.model import MODELS, held_out, local_offset, scores


@pytest.mark.parametrize("sensor", ["S2", "L8"])
def test_flat_spectrum_keeps_its_value(sensor):
    wl = np.arange(350, 901)
    for v in convolve(wl, np.full((2, wl.size), 0.01), sensor).values():
        assert np.allclose(v, 0.01)


def test_band_centre_is_in_the_right_place():
    wl = np.arange(350, 901)
    b = convolve(wl, wl[None].astype(float), "S2")
    assert abs(b["red"][0] - 665) < 3 and abs(b["nir"][0] - 704) < 3


def fake(n=600):
    rng = np.random.default_rng(0)
    rho = 10 ** rng.uniform(-2.5, -0.8, n)
    y = 300 * rho / (1 - rho / 0.25)
    return np.column_stack([rho * k / np.pi for k in (0.6, 0.9, 1, 0.5)]), y


@pytest.mark.parametrize("name", MODELS)
def test_model_recovers_known_relation(name):
    X, y = fake()
    assert scores(y[400:], MODELS[name]().fit(X[:400], y[:400]).predict(X[400:]))["median_error_pct"] < 10


def test_held_out_never_uses_the_same_group():
    X, y = fake(200)
    g = np.repeat(np.arange(10), 20)
    y2 = y.copy(); y2[g == 3] *= 1000           # corrupt one group only
    a, b = held_out("nechad", X, y, g), held_out("nechad", X, y2, g)
    assert np.allclose(a[g == 3], b[g == 3])    # its own predictions cannot change


def test_offset_and_scores():
    y = np.array([10., 20, 40])
    assert np.isclose(local_offset(y / 2, y), 2)
    s = scores(y, y / 2)
    assert np.isclose(s["bias_pct"], -100) and np.isclose(s["median_error_pct"], 100)


def test_lagoon_sets_load():
    assert {k: len(load(k)[0]) > 60 for k in SETS} == dict.fromkeys(SETS, True)
