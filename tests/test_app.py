import numpy as np
import pandas as pd
import pytest
import xarray as xr
from streamlit.testing.v1 import AppTest

from akua_global import lagoon
from akua_global.acolite import read_points
from akua_global.estimate import cross_checked_correction, estimate, train


@pytest.mark.parametrize("target", ["tss", "turbidity", "chla"])
def test_app_runs(target):
    at = AppTest.from_file("../app.py", default_timeout=60).run()
    at.sidebar.radio[0].set_value(target).run()
    assert not at.exception and not at.error
    assert at.dataframe


def test_edited_lagoon_rows_are_left_out():
    d, _ = lagoon.load("Pajarales, Sentinel-2")
    assert len(d) == 101


def test_range_holds_about_two_thirds_on_the_lagoon():
    d, _ = lagoon.load("Pajarales, Sentinel-2")
    e = estimate(train("tss"), d)
    assert 0.55 < ((d.tss >= e.low) & (d.tss <= e.high)).mean() < 0.8


def test_correction_ignores_its_own_date():
    y, p, t = np.array([2., 2, 2, 90]), np.ones(4), np.array(["a", "a", "b", "c"])
    assert np.isclose(cross_checked_correction(y, p, t)[3], 2)


@pytest.mark.parametrize("prefix,scale", [("Rrs", 1), ("rhow", 1 / np.pi)])
def test_reads_acolite_points(tmp_path, prefix, scale):
    lon, lat = np.meshgrid(np.linspace(-74.6, -74.5, 100), np.linspace(10.8, 10.9, 100))
    names = {"lat": (("y", "x"), lat), "lon": (("y", "x"), lon)}
    names |= {f"{prefix}_{w}": (("y", "x"), np.full((100, 100), v)) for w, v in ((492, .01), (559, .02), (665, .03), (704, .04))}
    xr.Dataset(names).to_netcdf(tmp_path / "a.nc")
    out, kind = read_points(tmp_path / "a.nc", pd.DataFrame({"lat": [10.85, 5.0], "lon": [-74.55, -74.55]}))
    assert kind == prefix and np.allclose(out.iloc[0], np.array([.01, .02, .03, .04]) * scale) and out.iloc[1].isna().all()
