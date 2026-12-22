"""Read band reflectance at sample points from an ACOLITE L2R or L2W NetCDF file."""
import re

import numpy as np
import pandas as pd
import xarray as xr

CENTRES = {"blue": 492, "green": 560, "red": 665, "nir": 704}
SCALE = {"Rrs": 1.0, "rhow": 1 / np.pi, "rhos": 1 / np.pi}


def read_points(path, points, window=1, max_distance_deg=0.002):
    """points: lat, lon. Returns the median Rrs of a (2*window+1)^2 pixel box; NaN when off the image."""
    with xr.open_dataset(path) as ds:
        for prefix, scale in SCALE.items():
            wl = {int(m[1]): v for v in ds.data_vars if (m := re.fullmatch(prefix + r"_(\d+)", v))}
            pick = {b: wl[min(wl, key=lambda w: abs(w - c))] for b, c in CENTRES.items()} if wl else {}
            if pick and all(abs(int(v.split("_")[1]) - CENTRES[b]) <= 10 for b, v in pick.items()):
                break
        else:
            raise ValueError("No Rrs, rhow or rhos bands near 492, 560, 665 and 704 nm in this file.")
        lat, lon = ds["lat"].to_numpy(), ds["lon"].to_numpy()
        data, rows = {b: ds[v].to_numpy() for b, v in pick.items()}, []
        for a, o in zip(points["lat"], points["lon"]):
            dist = (lat - a) ** 2 + ((lon - o) * np.cos(np.radians(a))) ** 2
            i, j = np.unravel_index(np.nanargmin(dist), dist.shape)
            row = dict.fromkeys(CENTRES, np.nan)
            if dist[i, j] ** .5 <= max_distance_deg:
                for b, z in data.items():
                    box = z[max(i - window, 0):i + window + 1, max(j - window, 0):j + window + 1]
                    if np.isfinite(box).any():
                        row[b] = float(np.nanmedian(box)) * scale
            rows.append(row)
    return pd.DataFrame(rows, index=points.index), prefix
