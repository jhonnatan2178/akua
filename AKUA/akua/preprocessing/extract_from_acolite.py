import xarray as xr
import pandas as pd
import numpy as np
import glob
import os
import re


def extract_acolite_to_points(nc_folder, df_points, window_size=1, max_days=3):
    """
    window_size:
        0 → pixel
        1 → 3x3
        2 → 5x5

    max_days:
        tolerancia temporal
    """

    results = []

    nc_files = glob.glob(os.path.join(nc_folder, "*L2W.nc"))
    print(f"Archivos ACOLITE: {len(nc_files)}")

    # =============================
    # EXTRAER FECHA DE NOMBRE ARCHIVO
    # =============================
    def get_date_from_filename(nc_file):
        # ejemplo:
        # S2A_MSI_2023_02_22_15_30_15_T18PWS_CGSM_L2W.nc
        match = re.search(r"(\d{4})_(\d{2})_(\d{2})", nc_file)
        if match:
            y, m, d = match.groups()
            return pd.to_datetime(f"{y}-{m}-{d}")
        return None

    for nc in nc_files:

        scene_date = get_date_from_filename(nc)

        if scene_date is None:
            print(f"No se pudo leer fecha: {nc}")
            continue

        print(f"\nProcesando: {nc}")
        print(f"Fecha escena: {scene_date.date()}")

        ds = xr.open_dataset(nc)

        lons = ds["lon"].values
        lats = ds["lat"].values

        spm = ds["SPM_Nechad2016_665"].values
        chl = ds["chl_oc3"].values
        turb = ds["TUR_Nechad2009_665"].values

        # =============================
        # MATCH TEMPORAL
        # =============================
        df_valid = df_points[
            (df_points["fecha"] >= scene_date - pd.Timedelta(days=max_days)) &
            (df_points["fecha"] <= scene_date + pd.Timedelta(days=max_days))
        ]

        print(f"Puntos compatibles: {len(df_valid)}")

        if df_valid.empty:
            continue

        for _, row in df_valid.iterrows():

            # =============================
            # PIXEL MÁS CERCANO
            # =============================
            dist = (lons - row["lon"])**2 + (lats - row["lat"])**2
            iy, ix = np.unravel_index(np.argmin(dist), dist.shape)

            # =============================
            # VENTANA (3x3, 5x5...)
            # =============================
            w = window_size

            y_min = max(iy - w, 0)
            y_max = min(iy + w + 1, spm.shape[0])

            x_min = max(ix - w, 0)
            x_max = min(ix + w + 1, spm.shape[1])

            spm_win = spm[y_min:y_max, x_min:x_max]
            chl_win = chl[y_min:y_max, x_min:x_max]
            turb_win = turb[y_min:y_max, x_min:x_max]

            # =============================
            # PROMEDIO (anti-ruido 🔥)
            # =============================
            spm_val = np.nanmean(spm_win)
            chl_val = np.nanmean(chl_win)
            turb_val = np.nanmean(turb_win)

            results.append({
                "lat": row["lat"],
                "lon": row["lon"],
                "fecha_insitu": row["fecha"],
                "fecha_sat": scene_date,
                "delta_dias": abs((scene_date - row["fecha"]).days),
                "target": row.get("target", np.nan),
                "SPM": spm_val,
                "CHL_sat": chl_val,
                "TURB": turb_val,
            })

    df_out = pd.DataFrame(results)

    print(f"\nFilas generadas: {len(df_out)}")

    # 🔥 OPCIONAL: quedarte con el mejor match por punto
    df_out = df_out.sort_values("delta_dias")
    df_out = df_out.drop_duplicates(subset=["lat", "lon", "fecha_insitu"])

    print(f"Filas después de filtrar mejor match: {len(df_out)}")

    return df_out