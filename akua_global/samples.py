"""Clean field samples to pair with satellite images: GEMStat lakes and the Colombian lagoons.

Rebuild data/gemstat/samples.csv.gz from the archive (https://zenodo.org/records/18459694, GFQA_v3.zip):
    python -m akua_global.samples path/to/unzipped/GFQA_v3
"""
import sys
from pathlib import Path

import pandas as pd

DATA = Path(__file__).parents[1] / "data"
SAMPLES = DATA / "gemstat" / "samples.csv.gz"
START = "2013-04-11"                              # first harmonized Landsat 8 image
FILES = {"Water.csv", "Optical.csv", "Pigment.csv"}
# GEMStat code: our name, unit in GEMStat, factor to our unit, plausible range in our unit
CODES = {"TSS": ("tss", "mg/l", 1, .1, 5000), "TURB": ("turbidity", "NTU", 1, .05, 5000),
         "TRANS": ("secchi", "m", 1, .01, 50), "Chl-a": ("chla", "mg/l", 1000, .05, 2000)}   # mg/L to mg/m3
VARIABLES = [v[0] for v in CODES.values()]


def clean(d):
    """One row per station and day. Values below the detection limit are dropped and marked."""
    d = d[d["Parameter Code"].isin(CODES) & d["Water Type"].str.contains("Lake|Reserv|Wetl", na=False)].copy()
    d["date"] = pd.to_datetime(d["Sample Date"], errors="coerce")
    d = d[(d["date"] >= START) & d["Latitude"].notna() & d["Longitude"].notna()]
    spec = d["Parameter Code"].map(CODES)
    d["variable"] = spec.str[0]
    d["value"] = pd.to_numeric(d["Value"], errors="coerce") * spec.str[2]
    d = d[(d["Unit"] == spec.str[1]) & d["value"].between(spec.str[3], spec.str[4])]
    # Satellites see the surface. Transparency has no sampling depth.
    d = d[(pd.to_numeric(d["Depth"], errors="coerce") <= 1) | (d["variable"] == "secchi")]
    # India reports transparency of 8 to 138 "m" in lakes: the unit is wrong, and unknown.
    d = d[~((d["variable"] == "secchi") & (d["Country Name"] == "India"))]
    d = d[~d["Data Quality"].isin(["Suspect"])]
    limit = d["Value Flags"].isin(["<", ">"])
    key = ["GEMS Station Number", "Country Name", "Latitude", "Longitude", "date"]
    out = d[~limit].pivot_table(index=key, columns="variable", values="value", aggfunc="median")
    cens = d[limit].groupby(key)["variable"].agg(lambda s: " ".join(sorted(set(s)))).rename("beyond_limit")
    out = out.join(cens).reset_index().rename(columns={"GEMS Station Number": "station", "Country Name": "country",
                                                       "Latitude": "lat", "Longitude": "lon"})
    return out.assign(source="gemstat")


def gemstat(folder):
    folder = Path(folder)
    st = pd.read_csv(folder / "GEMStat_station_metadata.csv", encoding="latin1", low_memory=False)
    st = st[["GEMS Station Number", "Country Name", "Water Type", "Latitude", "Longitude"]]
    d = pd.concat(pd.read_csv(folder / f, encoding="latin1", low_memory=False) for f in sorted(FILES))
    return clean(d.merge(st, on="GEMS Station Number", how="left"))


def lagoons():
    """Suspended solids only. No reflectance is read from these tables."""
    out = []
    for f in ("pajarales_s2_acolite", "pajarales_l8_acolite", "cgsm_l8_acolite"):
        d = pd.read_csv(DATA / "lagoon" / f"{f}.csv", sep=";")
        if "latitud" in d and "lat" not in d:
            d = d.rename(columns={"latitud": "lat", "longitud": "lon"})
        out.append(pd.DataFrame({"lat": pd.to_numeric(d["lat"], errors="coerce"), "lon": pd.to_numeric(d["lon"], errors="coerce"),
                                 "date": pd.to_datetime(d["fecha"], dayfirst=True, format="mixed").dt.normalize(),
                                 "tss": d["concentracion"], "lagoon": f.split("_")[0]}))
    d = pd.concat(out)
    d = d[d["lat"].between(10.5, 11.2) & d["lon"].between(-74.8, -74.2)]       # some longitudes are damaged
    d["lat"], d["lon"] = d["lat"].round(5), d["lon"].round(5)
    d["station"] = d["lagoon"] + "_" + d.groupby(["lat", "lon"]).ngroup().astype(str)
    d = d.groupby(["station", "lat", "lon", "date"], as_index=False)["tss"].median()
    return d.assign(country="Colombia", source="lagoon")


def build(folder):
    d = pd.concat([gemstat(folder), lagoons()], ignore_index=True).sort_values(["source", "station", "date"])
    d["date"] = d["date"].dt.strftime("%Y-%m-%d")
    d.insert(0, "sample", d["station"].astype(str) + "_" + d["date"])
    assert d["sample"].is_unique
    return d[["sample", "source", "station", "country", "lat", "lon", "date", *VARIABLES, "beyond_limit"]]


if __name__ == "__main__":
    d = build(sys.argv[1])
    d.to_csv(SAMPLES, index=False, float_format="%.6g", compression={"method": "gzip", "mtime": 0})
    print(d.groupby("source")[["sample", *VARIABLES]].count().to_string())
