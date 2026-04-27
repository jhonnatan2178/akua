import sys
import os

# IMPORTANTE: asegurar path del proyecto
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import pandas as pd
import threading
import geopandas as gpd
from shapely.geometry import Point
from akua.preprocessing.extract_from_acolite import extract_acolite_to_points
from akua.core.pipeline import run_pipeline

# ================================
# GEE
# ================================
try:
    import ee
    ee.Initialize()
    ee_available = True
except Exception as e:
    ee_available = False
    print("WARNING GEE:", e)

# ================================
# VARIABLES
# ================================
df = None
SHP_PATH = r"C:\Doctorado_ALL\ANDES\CGSM_EWS\shp_files\CGSM_final.shp"

# ================================
# UI
# ================================
root = tk.Tk()
root.title("AKUA - Sentinel Match Tool")
root.geometry("420x580")

status_label = tk.Label(root, text="Estado: listo")
status_label.pack(pady=5)

mode_var = tk.StringVar(value="download")

# ================================
# CARGAR CSV
# ================================
def load_csv():
    global df

    file_path = filedialog.askopenfilename(filetypes=[("CSV files", "*.csv")])
    if not file_path:
        return

    try:
        df = pd.read_csv(file_path, sep=None, engine="python")

        cols = list(df.columns)

        combo_lat["values"] = cols
        combo_lon["values"] = cols
        combo_date["values"] = cols
        combo_target["values"] = cols

        messagebox.showinfo("OK", f"CSV cargado: {len(df)} filas")

    except Exception as e:
        messagebox.showerror("Error", str(e))

# ================================
# LIMPIEZA
# ================================
def clean_data(df_input, lat, lon, date, target):
    df_clean = df_input[[lat, lon, date, target]].copy()
    df_clean.columns = ["lat", "lon", "fecha", "target"]

    df_clean["lat"] = pd.to_numeric(df_clean["lat"].astype(str).str.replace(",", "."), errors="coerce")
    df_clean["lon"] = pd.to_numeric(df_clean["lon"].astype(str).str.replace(",", "."), errors="coerce")
    df_clean["target"] = pd.to_numeric(df_clean["target"].astype(str).str.replace(",", "."), errors="coerce")

    df_clean["fecha"] = pd.to_datetime(df_clean["fecha"], errors="coerce", dayfirst=True)

    df_clean = df_clean.dropna()

    return df_clean.sort_values(by="fecha")

# ================================
# FILTRO SHP
# ================================
def filter_points_by_shp(df_clean):
    gdf_shp = gpd.read_file(SHP_PATH)

    gdf_points = gpd.GeoDataFrame(
        df_clean,
        geometry=[Point(xy) for xy in zip(df_clean["lon"], df_clean["lat"])],
        crs="EPSG:4326"
    )

    if gdf_shp.crs != gdf_points.crs:
        gdf_shp = gdf_shp.to_crs(gdf_points.crs)

    gdf_filtered = gdf_points[gdf_points.within(gdf_shp.unary_union)]

    return pd.DataFrame(gdf_filtered.drop(columns="geometry")), gdf_shp

# ================================
# PROCESO PRINCIPAL
# ================================
def run_match_process():
    global df

    try:
        # =============================
        # LIMPIEZA
        # =============================
        update_status("Limpiando datos...")

        df_clean = clean_data(
            df,
            combo_lat.get(),
            combo_lon.get(),
            combo_date.get(),
            combo_target.get(),
        )

        # 🔥 FILTRO CRÍTICO (Sentinel-2 inicia ~2015)
        df_clean = df_clean[df_clean["fecha"] >= pd.Timestamp("2015-06-23")]

        if df_clean.empty:
            root.after(0, lambda: messagebox.showerror("Error", "No hay datos válidos después de 2015"))
            return

        # =============================
        # FILTRAR AOI
        # =============================
        update_status("Filtrando puntos por AOI...")

        df_clean, gdf_shp = filter_points_by_shp(df_clean)

        if df_clean.empty:
            root.after(0, lambda: messagebox.showerror("Error", "No hay puntos dentro del AOI"))
            return

        # =============================
        # AOI
        # =============================
        update_status("Calculando AOI...")

        centroid = gdf_shp.geometry.unary_union.centroid
        lon_c, lat_c = centroid.x, centroid.y

        aoi = ee.Geometry.Point([lon_c, lat_c]).buffer(3000)

        # =============================
        # FECHAS
        # =============================
        min_date = df_clean["fecha"].min() - pd.Timedelta(days=3)
        max_date = df_clean["fecha"].max() + pd.Timedelta(days=3)

        update_status("Consultando Sentinel-2...")

        collection = (
            ee.ImageCollection("COPERNICUS/S2_HARMONIZED")
            .filterBounds(aoi)
            .filterDate(min_date.strftime("%Y-%m-%d"), max_date.strftime("%Y-%m-%d"))
            .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 30))
        )

        # =============================
        # CATÁLOGO
        # =============================
        def img_to_feature(img):
            return ee.Feature(None, {
                "id": img.get("system:index"),
                "date": ee.Date(img.get("system:time_start")).format("YYYY-MM-dd"),
                "cloud": img.get("CLOUDY_PIXEL_PERCENTAGE")
            })

        catalog = collection.map(img_to_feature)

        catalog_info = catalog.getInfo()

        if "features" not in catalog_info or len(catalog_info["features"]) == 0:
            messagebox.showwarning("Aviso", "No hay imágenes disponibles")
            return

        catalog_df = pd.json_normalize([f["properties"] for f in catalog_info["features"]])
        catalog_df["date"] = pd.to_datetime(catalog_df["date"])

        # =============================
        # MATCH TEMPORAL
        # =============================
        update_status("Haciendo match...")

        results = []

        for _, row in df_clean.iterrows():
            subset = catalog_df[
                (catalog_df["date"] >= row["fecha"] - pd.Timedelta(days=3)) &
                (catalog_df["date"] <= row["fecha"] + pd.Timedelta(days=3))
            ].copy()

            if subset.empty:
                continue

            subset["lat"] = row["lat"]
            subset["lon"] = row["lon"]
            subset["fecha_insitu"] = row["fecha"]
            subset["target"] = row["target"]
            subset["delta"] = (subset["date"] - row["fecha"]).dt.days.abs()

            results.append(subset)

        if not results:
            messagebox.showwarning("Aviso", "Sin coincidencias")
            return

        df_result = pd.concat(results, ignore_index=True)

        # =============================
        # TOP ESCENAS
        # =============================
        df_result = df_result.sort_values(["delta", "cloud"])
        df_result = df_result.drop_duplicates(subset="id")

        print(df_result[["id", "date", "fecha_insitu", "delta"]])

        # =============================
        # PIPELINE
        # =============================
        update_status("Ejecutando ACOLITE...")

        mode = mode_var.get()

        if mode == "download":
            run_pipeline(df_result, SHP_PATH, mode="download")

        elif mode == "local":
            folder = filedialog.askdirectory(title="Selecciona carpeta SAFE")

            if not folder:
                return

            run_pipeline(df_result, SHP_PATH, mode="local", safe_path=folder)

        # =============================
        # VALIDAR OUTPUT
        # =============================
        nc_folder = "data/processed_acolite"

        nc_files = [f for f in os.listdir(nc_folder) if f.endswith("L2W.nc")]

        if len(nc_files) == 0:
            raise ValueError("ACOLITE no generó L2W")

        print(f"L2W generados: {len(nc_files)}")

        # =============================
        # 🔥 EXTRACCIÓN CORRECTA
        # =============================
        update_status("Extrayendo datos correctamente...")

        from akua.preprocessing.extract_from_acolite import extract_acolite_to_points

        # 🔥 USAMOS df_result (NO df_clean)
        df_samples = extract_acolite_to_points(
            nc_folder=nc_folder,
            df_points=df_result,
            window_size=1
        )

        # =============================
        # GUARDAR
        # =============================
        output_csv = "data/samples_acolite.csv"
        df_samples.to_csv(output_csv, index=False)

        print(f"Dataset final: {output_csv}")

        # =============================
        # VALIDACIÓN RÁPIDA
        # =============================
        print("Rango fechas extraídas:")
        print(df_samples["date"].min(), df_samples["date"].max())

        update_status("Proceso completo")

    except Exception as e:
        messagebox.showerror("Error", str(e))
        update_status("Error")

# ================================
# THREAD
# ================================
def run_match():
    if df is None:
        messagebox.showerror("Error", "Carga CSV primero")
        return

    if not ee_available:
        messagebox.showerror("Error", "GEE no disponible")
        return

    thread = threading.Thread(target=run_match_process)
    thread.start()

# ================================
# STATUS
# ================================
def update_status(msg):
    root.after(0, lambda: status_label.config(text=f"Estado: {msg}"))

# ================================
# UI ELEMENTS
# ================================
tk.Button(root, text="Cargar CSV", command=load_csv).pack(pady=10)

tk.Label(root, text="Latitud").pack()
combo_lat = ttk.Combobox(root)
combo_lat.pack()

tk.Label(root, text="Longitud").pack()
combo_lon = ttk.Combobox(root)
combo_lon.pack()

tk.Label(root, text="Fecha").pack()
combo_date = ttk.Combobox(root)
combo_date.pack()

tk.Label(root, text="Concentración").pack()
combo_target = ttk.Combobox(root)
combo_target.pack()

tk.Button(root, text="Buscar imágenes Sentinel-2", command=run_match).pack(pady=20)

# MODOS
tk.Label(root, text="Modo").pack()

tk.Radiobutton(root, text="Descargar imágenes", variable=mode_var, value="download").pack()
tk.Radiobutton(root, text="Usar imágenes locales", variable=mode_var, value="local").pack()

root.mainloop()