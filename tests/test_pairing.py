import json

import numpy as np
import pandas as pd
import pytest

from akua_global import pair
from akua_global.samples import SAMPLES, clean

ee = pytest.importorskip("ee")


@pytest.fixture
def offline_ee():
    """Earth Engine's own function list, shipped with the library: requests are built and type-checked, not sent."""
    from ee import apitestcase
    case = apitestcase.ApiTestCase()
    case.setUp()
    yield
    case.tearDown()


def test_request_builds(offline_ee):
    s = pd.read_csv(SAMPLES).tail(3)
    text = json.dumps(ee.serializer.encode(pair.pairs(s, 1), for_cloud_api=True))
    for word in ("HLSL30", "HLSS30", "Image.reduceRegion", "Reducer.median", "bitwiseAnd", s["sample"].iloc[0]):
        assert word in text


def test_full_chunk_is_below_the_request_limit(offline_ee):
    _, part = next(pair.chunks(pd.read_csv(SAMPLES), 1))
    assert len(json.dumps(ee.serializer.encode(pair.pairs(part, 1), for_cloud_api=True))) < 9e6


def raw(**k):
    return {"GEMS Station Number": "A", "Country Name": "X", "Water Type": "Lake station", "Latitude": 1.0, "Longitude": 2.0,
            "Sample Date": "2020-01-01", "Depth": 0.5, "Parameter Code": "TSS", "Unit": "mg/l", "Value": 10, "Value Flags": np.nan,
            "Data Quality": "Fair"} | k


def test_cleaning():
    d = clean(pd.DataFrame([
        raw(Value=10), raw(Value=20), raw(**{"Parameter Code": "Chl-a", "Value": .005}),
        raw(**{"Parameter Code": "TURB", "Unit": "NTU", "Value": 2, "Value Flags": "<"}),
        raw(**{"Parameter Code": "TRANS", "Unit": "m", "Value": 1e11, "Depth": np.nan}),
        raw(Value=999, Depth=20), raw(**{"GEMS Station Number": "B", "Water Type": "River station"})]))
    assert len(d) == 1
    r = d.iloc[0]
    assert r.tss == 15 and np.isclose(r.chla, 5) and r.beyond_limit == "turbidity" and "secchi" not in d


def test_join(tmp_path):
    s = pd.DataFrame({"sample": ["a", "b", "c"], "date": ["2020-01-02"] * 3, "tss": [1., 2., 3.]})

    def row(sample, image, time, red, n, nir=.02, sensor="S30"):
        return dict(sample=sample, sensor=sensor, image=image, image_time=time, green_median=.05, red_median=red, nir_median=nir, red_count=n)
    pd.DataFrame([row("a", "far", "2020-01-01T15:00:00", .1, 9),
                  row("a", "tile1", "2020-01-02T15:00:00", .10, 9), row("a", "tile2", "2020-01-02T15:00:00", .12, 9),
                  row("a", "landsat", "2020-01-03T15:00:00", .1, 9, sensor="L30"),
                  row("b", "negative", "2020-01-02T15:00:00", -.01, 9),
                  row("c", "plants", "2020-01-02T15:00:00", .04, 9, nir=.13), row("c", "water", "2020-01-03T15:00:00", .04, 9)]
                 ).to_csv(tmp_path / "akua_pairs_1d_000.csv", index=False)
    d = pair.join(tmp_path, s)
    assert list(zip(d["sample"], d["sensor"], d["lag_days"], d["tiles"])) == [("a", "L30", 1, 1), ("a", "S30", 0, 2), ("c", "S30", 1, 1)]
    assert np.isclose(d["red_median"][1], .11) and np.isclose(d["red_tile_ratio"][1], 1.2)


def test_shipped_samples():
    d = pd.read_csv(SAMPLES)
    assert d["sample"].is_unique and d["lat"].between(-90, 90).all() and d["lon"].between(-180, 180).all()
    assert (d.loc[d.source == "lagoon", "country"] == "Colombia").all() and (d.source == "lagoon").sum() == 184
