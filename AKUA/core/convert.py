import xarray as xr
import rasterio
from rasterio.transform import from_origin
import os
os.environ["PROJ_LIB"] = r"C:\Users\j.rodriguez2178\AppData\Roaming\Python\Python313\site-packages\rasterio\proj_data"
# Cargar NetCDF
ds = xr.open_dataset(r"C:\Users\j.rodriguez2178\Desktop\AKUA\data\processed\S2A_MSI_2025_08_12_15_30_16_T18PWT_L2W.nc")

# Seleccionar variables
bands = ["Rrs_443", "Rrs_492", "Rrs_560", "Rrs_665"]

data = []
for b in bands:
    data.append(ds[b].values)

import numpy as np
stack = np.stack(data)

# Coordenadas
lon = ds['lon'].values
lat = ds['lat'].values

# Crear transform
res_lon = (lon.max() - lon.min()) / lon.shape[1]
res_lat = (lat.max() - lat.min()) / lat.shape[0]

transform = from_origin(
    lon.min(),
    lat.max(),
    res_lon,
    res_lat
)
print(lon.shape, lat.shape)
# Guardar GeoTIFF
with rasterio.open(
    r"C:\Users\j.rodriguez2178\Desktop\AKUA\data\processed\output.tif",
    "w",
    driver="GTiff",
    height=stack.shape[1],
    width=stack.shape[2],
    count=stack.shape[0],
    dtype=stack.dtype,
    crs="EPSG:4326",
    transform=transform,
) as dst:
    for i in range(stack.shape[0]):
        dst.write(stack[i], i + 1)