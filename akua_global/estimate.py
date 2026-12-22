"""Fit the global models and estimate water quality with a tested error range."""
import numpy as np
import pandas as pd

from .gloria import banded
from .model import MODELS, NAMES, held_out, scores

# TSS and turbidity use the red band only: on the lagoons, the boosted model was thrown off by
# atmospheric correction errors in the other bands, although it scores better inside GLORIA.
CHOICE = {"tss": "nechad", "turbidity": "nechad", "chla": "boosted"}
UNITS = {"tss": "mg/L", "turbidity": "NTU", "chla": "mg/m³"}
LABEL = {"tss": "Suspended solids", "turbidity": "Turbidity", "chla": "Chlorophyll-a"}


def train(target, sensor="S2"):
    d = banded(sensor)
    d = d[d[target] > 0]
    X, y, name = d[NAMES].to_numpy(), d[target].to_numpy(), CHOICE[target]
    p = held_out(name, X, y, d["provider"].to_numpy(), 44 if name == "nechad" else 10)
    q = np.log(y / p)
    return {"model": MODELS[name]().fit(X, y), "low": np.exp(np.quantile(q, .16)), "high": np.exp(np.quantile(q, .84)),
            "red": d["red"].quantile([.01, .99]).tolist(), "test": pd.DataFrame({"measured": y, "predicted": p}),
            "scores": scores(y, p), "providers": d["provider"].nunique()}


def estimate(fit, bands, factor=1.0):
    """bands: table with blue, green, red, nir as Rrs (1/sr). The range should hold about 2 in 3 values."""
    p = fit["model"].predict(bands[NAMES].to_numpy(float)) * factor
    out = pd.DataFrame({"estimate": p, "low": p * fit["low"], "high": p * fit["high"]}, index=bands.index)
    out["outside_training_range"] = ~bands["red"].between(*fit["red"])
    out.loc[~(bands["red"] > 0), ["estimate", "low", "high"]] = np.nan
    return out


def cross_checked_correction(measured, predicted, dates):
    """Score a local correction on sampling dates that were not used to compute it."""
    y, p, dates = np.asarray(measured, float), np.asarray(predicted, float), np.asarray(dates)
    q, out = np.log(y / p), np.full(len(y), np.nan)
    for d in np.unique(dates):
        out[dates == d] = p[dates == d] * np.exp(np.median(q[dates != d]))
    return out
