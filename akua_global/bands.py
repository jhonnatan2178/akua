"""Turn hyperspectral reflectance into satellite bands using each sensor's spectral response."""
from pathlib import Path

import numpy as np

# Bands shared by the lagoon matchups and used as model inputs.
BANDS = {
    "S2": {"blue": "2", "green": "3", "red": "4", "nir": "5"},   # nir here is the 705 nm red edge
    "L8": {"blue": "2", "green": "3", "red": "4", "nir": "5"},   # 865 nm
}
FILES = {"S2": "S2A_MSI.txt", "L8": "L8_OLI.txt"}


def read_rsr(sensor):
    out, band = {}, None
    for line in (Path(__file__).parent / "rsr" / FILES[sensor]).read_text().splitlines():
        if line.upper().startswith(";; BAND"):
            band = line.split()[-1]
            out[band] = []
        elif band and line.strip() and not line.startswith(";"):
            out[band].append([float(v) for v in line.split()[:2]])
    return {b: np.array(v) for b, v in out.items()}


def convolve(wavelength, rrs, sensor):
    """rrs: (samples, wavelengths). A band is NaN when the spectrum does not cover its response."""
    wavelength, rrs = np.asarray(wavelength, float), np.atleast_2d(rrs).astype(float)
    rsr, out = read_rsr(sensor), {}
    for name, b in BANDS[sensor].items():
        w = np.interp(wavelength, rsr[b][:, 0], rsr[b][:, 1], left=0, right=0)
        use = w > 0.01
        out[name] = (rrs[:, use] * w[use]).sum(1) / w[use].sum()
    return out
