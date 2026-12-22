"""Field and satellite pairs from the Pajarales and Cienaga Grande lagoons (TSS, mg/L)."""
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).parents[1] / "data" / "lagoon"
SETS = {
    "Pajarales, Landsat 8": ("pajarales_l8_acolite.csv", "L8", "SR_B{}"),
    "Pajarales, Sentinel-2": ("pajarales_s2_acolite.csv", "S2", "SR_B{}"),
    "Cienaga Grande, Landsat 8": ("cgsm_l8_acolite.csv", "L8", "b{}"),
}


def load(name):
    """ACOLITE gives water-leaving reflectance (rho_w); dividing by pi gives Rrs."""
    file, sensor, col = SETS[name]
    d = pd.read_csv(DATA / file, sep=";")
    if "differs_from_corrected_file" in d:      # see data/lagoon/README.md
        d = d[~d["differs_from_corrected_file"]].reset_index(drop=True)
    out = pd.DataFrame({b: d[col.format(i)] / np.pi for b, i in zip(["blue", "green", "red", "nir"], range(2, 6))})
    out["tss"] = d["concentracion"]
    out["station"] = d["id_estacion"].astype(str) if "id_estacion" in d else (
        d["lat"].round(3).astype(str) + "," + d["lon"].round(3).astype(str))
    out["date"] = pd.to_datetime(d["sat_date"], dayfirst=True)
    return out[(out.tss > 0) & (out[["blue", "green", "red", "nir"]] > 0).all(axis=1)].reset_index(drop=True), sensor
