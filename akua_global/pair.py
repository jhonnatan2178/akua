"""Pair field samples with harmonized Landsat 8/9 and Sentinel-2 images (HLS v2) in Google Earth Engine.

    python -m akua_global.pair test   --project YOUR_PROJECT     # 30 samples, about a minute, saves nothing
    python -m akua_global.pair export --project YOUR_PROJECT     # sends every sample to your Google Drive
    python -m akua_global.pair status --project YOUR_PROJECT
    python -m akua_global.pair join   FOLDER_WITH_DOWNLOADED_CSVS   # writes matchups.csv
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

from .samples import SAMPLES, VARIABLES

SENSORS = {
    "L30": ("NASA/HLS/HLSL30/v002", {"B1": "coastal", "B2": "blue", "B3": "green", "B4": "red", "B5": "nir", "B6": "swir1", "B7": "swir2"}),
    "S30": ("NASA/HLS/HLSS30/v002", {"B1": "coastal", "B2": "blue", "B3": "green", "B4": "red", "B5": "red_edge1", "B6": "red_edge2",
                                     "B7": "red_edge3", "B8A": "nir", "B11": "swir1", "B12": "swir2"})}
BANDS = list(dict.fromkeys(b for _, m in SENSORS.values() for b in m.values()))
NOT_CLEAR, WATER = 0b11111, 0b100000     # Fmask bits 0-4: cirrus, cloud, next to cloud, shadow, snow. Bit 5: water
DRIVE, CHUNK, HALF_BOX, MIN_PIXELS = "akua_matchups", 5000, 45, 5
COLUMNS = ["sample", "sensor", "image", "image_time", "sun_zenith", *[f"{b}_median" for b in BANDS],
           *[f"{b}_stdDev" for b in ("green", "red")], "red_count"]


def pairs(samples, days):
    """Earth Engine table: one row per sample and image, with clear water pixels in a 90 m box."""
    import ee
    reducer = ee.Reducer.median().combine(ee.Reducer.stdDev(), sharedInputs=True).combine(ee.Reducer.count(), sharedInputs=True)

    def one_sensor(f, sensor):
        name, bands = SENSORS[sensor]
        day, box = ee.Date(f.get("date")), f.geometry().buffer(HALF_BOX).bounds()

        def one_image(img):
            q = img.select("Fmask").toInt()
            ok = q.bitwiseAnd(NOT_CLEAR).eq(0).And(q.bitwiseAnd(WATER).neq(0))
            red = img.select("B4")
            s = img.select(list(bands), list(bands.values())).updateMask(ok).reduceRegion(
                reducer=reducer, geometry=box, crs=red.projection(), scale=30)
            return ee.Feature(None, s).set({"sample": f.get("sample"), "sensor": sensor, "image": img.get("system:index"),
                                            "image_time": img.date().format("YYYY-MM-dd'T'HH:mm:ss"),
                                            "sun_zenith": img.get("MEAN_SUN_ZENITH_ANGLE")})
        images = ee.ImageCollection(name).filterBounds(f.geometry()).filterDate(day.advance(-days, "day"), day.advance(days + 1, "day"))
        return ee.FeatureCollection(images.map(one_image)).filter(ee.Filter.gte("red_count", MIN_PIXELS))

    points = ee.FeatureCollection([ee.Feature(ee.Geometry.Point([r.lon, r.lat]), {"sample": r.sample, "date": r.date})
                                   for r in samples.itertuples()])
    return ee.FeatureCollection([points.map(lambda f, s=s: one_sensor(ee.Feature(f), s)).flatten() for s in SENSORS]).flatten()


def chunks(samples, days):
    for i in range(0, len(samples), CHUNK):
        yield f"akua_pairs_{days}d_{i // CHUNK:03d}", samples.iloc[i:i + CHUNK]


def connect(project):
    import ee
    try:
        ee.Initialize(project=project)
    except Exception:
        ee.Authenticate()                 # opens your browser once
        ee.Initialize(project=project)
    return ee


def test(samples, days, project):
    ee = connect(project)
    pick = pd.concat([samples[(samples.source == "gemstat") & (samples.date >= "2018")].sample(20, random_state=0),
                      samples[(samples.source == "lagoon") & (samples.date >= "2018")].sample(10, random_state=0)])
    rows = [f["properties"] for f in pairs(pick, days).getInfo()["features"]]
    if not rows:
        sys.exit("Connected, but none of the 30 samples had a clear image. Try --days 3.")
    d = pd.DataFrame(rows).reindex(columns=COLUMNS)
    print(d[["sample", "sensor", "image_time", "green_median", "red_median", "nir_median", "red_count"]].round(4).to_string(index=False))
    print(f"\n{d['sample'].nunique()} of {len(pick)} samples have a clear image.")
    ok = d["red_median"].between(-.05, 1).all()
    print("Reflectance values look right (between 0 and 1)." if ok else "PROBLEM: reflectance is outside 0-1. Do not export; the scale is wrong.")


def export(samples, days, project):
    ee = connect(project)
    known = {t["description"] for t in ee.data.getTaskList() if t["state"] in ("READY", "RUNNING", "COMPLETED")}
    for name, part in chunks(samples, days):
        if name in known:
            print("already sent", name)
            continue
        ee.batch.Export.table.toDrive(collection=pairs(part, days), description=name, folder=DRIVE,
                                      fileNamePrefix=name, fileFormat="CSV", selectors=COLUMNS).start()
        print("sent", name, len(part), "samples")
    print(f"\nEarth Engine is working on its servers; you can close this. Results go to the Drive folder {DRIVE}.")


def status(project):
    for t in connect(project).data.getTaskList():
        if t["description"].startswith("akua_pairs_"):
            print(t["description"], t["state"], t.get("error_message", ""))


def join(folder, samples):
    """One row per sample and sensor: the closest image that shows open water."""
    files = sorted(Path(folder).glob("akua_pairs_*.csv"))
    if not files:
        sys.exit(f"No akua_pairs_*.csv files in {folder}")
    d = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    d = d[(d["red_count"] >= MIN_PIXELS) & (d["red_median"] > 0)]
    # Near infrared above both green and red means plants, land or floating algae, even where Fmask says water.
    plants = d["nir_median"] > d[["green_median", "red_median"]].max(axis=1)
    print(f"{plants.sum()} of {len(d)} rows look like plants or land and are left out")
    d = d[~plants]
    # Overlapping tiles repeat an image with a different atmospheric correction: average them and keep the disagreement.
    key = ["sample", "sensor", "image_time"]
    g = d.groupby(key)
    ratio = (g["red_median"].max() / g["red_median"].min()).rename("red_tile_ratio")
    d = g.mean(numeric_only=True).join(g.size().rename("tiles")).join(ratio).join(g["image"].first()).reset_index()
    d = d.merge(samples, on="sample", validate="many_to_one")
    d["lag_days"] = (pd.to_datetime(d["image_time"]).dt.normalize() - pd.to_datetime(d["date"])).dt.days
    d = d.assign(gap=d["lag_days"].abs()).sort_values(["gap", "red_count"], ascending=[True, False], kind="stable")
    return d.drop_duplicates(["sample", "sensor"]).drop(columns="gap").sort_values(["sample", "sensor"]).reset_index(drop=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["test", "export", "status", "join"])
    p.add_argument("folder", nargs="?")
    p.add_argument("--project", help="your Google Cloud project with Earth Engine enabled")
    p.add_argument("--days", type=int, default=1, help="largest gap between sample and image (default 1)")
    a = p.parse_args()
    if a.command == "join":
        if not a.folder:
            p.error("join needs the folder that holds the downloaded CSV files")
        d = join(a.folder, pd.read_csv(SAMPLES))
        d.to_csv("matchups.csv", index=False)
        print(d.groupby(["source", "sensor"])[["sample", *VARIABLES]].count().to_string(), "\n\nSaved matchups.csv")
        return
    if not a.project:
        p.error("--project is needed")
    if a.command == "status":
        status(a.project)
    else:
        (test if a.command == "test" else export)(pd.read_csv(SAMPLES), a.days, a.project)


if __name__ == "__main__":
    main()
