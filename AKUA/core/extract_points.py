import rasterio
import pandas as pd
import numpy as np

def extract_values(raster_path, df_points):
    results = []

    with rasterio.open(raster_path) as src:
        nodata = src.nodata
        bounds = src.bounds

        for _, row in df_points.iterrows():
            lat = row['lat']
            lon = row['lon']

            # Validación espacial
            if not (bounds.left <= lon <= bounds.right and
                    bounds.bottom <= lat <= bounds.top):
                continue

            try:
                row_pix, col_pix = src.index(lon, lat)

                # Leer todas las bandas en ese pixel
                values = [src.read(band)[row_pix, col_pix] for band in range(1, src.count + 1)]

                # Filtrar nodata
                if nodata is not None and any(v == nodata for v in values):
                    continue

                data = row.to_dict()

                for i, val in enumerate(values):
                    data[f'B{i+1}'] = float(val)

                results.append(data)

            except Exception as e:
                print(f"Error en punto {lat},{lon}: {e}")
                continue

    return pd.DataFrame(results)