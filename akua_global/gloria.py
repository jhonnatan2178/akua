"""Load GLORIA (Lehmann et al., 2023): field reflectance spectra paired with lab measurements."""
from pathlib import Path

import pandas as pd

from .bands import BANDS, convolve

TARGETS = {"tss": "TSS", "chla": "Chla", "turbidity": "Turbidity"}
# Oxygen_signal is kept: it marks a narrow artefact near 760 nm, outside the bands used here.
DROP_FLAGS = ["Noisy_red", "Noisy_blue", "Baseline_shift", "Negative_uv_slope", "QWIP_fail", "Suspect"]


def load(folder, sensor):
    folder = Path(folder)
    meta = pd.read_csv(folder / "GLORIA_meta_and_lab.csv", low_memory=False)
    flags = pd.read_csv(folder / "GLORIA_qc_flags.csv")
    rrs = pd.read_csv(folder / "GLORIA_Rrs.csv")
    cols = [c for c in rrs if c.startswith("Rrs_")]
    bands = pd.DataFrame(convolve([int(c[4:]) for c in cols], rrs[cols].to_numpy(float), sensor))
    bands["GLORIA_ID"] = rrs["GLORIA_ID"]
    d = bands.merge(meta, on="GLORIA_ID").merge(flags[["GLORIA_ID", *DROP_FLAGS]], on="GLORIA_ID", how="left")
    d = d[d[DROP_FLAGS].apply(pd.to_numeric, errors="coerce").fillna(0).eq(0).all(axis=1)]
    d = d[d["red"] > 0]          # other bands may be missing: some spectra stop before 900 nm
    out = d[[*BANDS[sensor], "GLORIA_ID", "Country", "Water_body_type", "Site_name"]].copy()
    out["provider"] = d["Organization_ID"].astype(object).fillna("unknown").astype(str).to_numpy()
    for name, col in TARGETS.items():
        out[name] = pd.to_numeric(d[col], errors="coerce")
    return out[out[list(TARGETS)].gt(0).any(axis=1)].reset_index(drop=True)


BANDED = Path(__file__).parents[1] / "data" / "gloria"


def banded(sensor):
    """The small band-level table shipped with this repository."""
    return pd.read_csv(BANDED / f"gloria_{sensor}.csv", dtype={"provider": str})


if __name__ == "__main__":       # python -m akua_global.gloria path/to/GLORIA_2022
    import sys
    for s in BANDS:
        load(sys.argv[1], s).to_csv(BANDED / f"gloria_{s}.csv", index=False, float_format="%.6g")
