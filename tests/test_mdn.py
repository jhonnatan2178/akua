import numpy as np
import pytest

pytest.importorskip("jax")
from akua_global.mdn import MDN


def test_mdn_learns_ranges_missing_values_and_splits():
    r = np.random.default_rng(0)
    X = np.exp(r.normal(-4, .5, (1500, 4)))
    y = 1000 * X[:, 2] * np.exp(r.normal(0, .3, 1500))
    Y = np.c_[y, np.where(r.random(1500) < .5, np.nan, 1 / X[:, 0])]
    W = np.ones((2, 1500)); W[0, 1000:] = 0
    q = MDN(members=2, steps=500).fit(X, Y, W).predict(X[1000:], split=0)
    assert (q[0] < q[1]).all() and (q[1] < q[2]).all()
    assert 0.55 < ((y[1000:] >= q[0, :, 0]) & (y[1000:] <= q[2, :, 0])).mean() < 0.8
    assert np.corrcoef(np.log(q[1, :, 1]), -np.log(X[1000:, 0]))[0, 1] > .95
