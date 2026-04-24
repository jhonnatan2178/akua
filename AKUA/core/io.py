import zipfile
import numpy as np
import rasterio

def read_band_from_safe(zip_path, band="B04"):
    with zipfile.ZipFile(zip_path, 'r') as z:

        band_file = [f for f in z.namelist() if band in f and f.endswith(".jp2")]

        if not band_file:
            return None

        with z.open(band_file[0]) as f:
            with rasterio.open(f) as src:
                data = src.read(1).astype(float)
                data[data == 0] = np.nan
                return data