import os
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from akua.core.image_analysis import analyze_folder
from core.visualization import plot_points_map
import pandas as pd
from core.extract_points import extract_values


# ================================
# Variables globales
# ================================
df = None
raster_path = None

# ================================
# UI
# ================================
root = tk.Tk()
root.title("Water Quality App")

# ================================
# Cargar CSV
# ================================
def load_csv():
    global df

    file_path = filedialog.askopenfilename(filetypes=[("CSV files", "*.csv")])
    if not file_path:
        return

    df = pd.read_csv(file_path, sep=";", encoding="utf-8")

    cols = list(df.columns)

    combo_lat["values"] = cols
    combo_lon["values"] = cols
    combo_date["values"] = cols
    combo_target["values"] = cols

    messagebox.showinfo("OK", "CSV cargado correctamente")

# ================================
# Cargar raster
# ================================
def load_raster():
    global raster_path

    raster_path = filedialog.askopenfilename(filetypes=[("GeoTIFF", "*.tif")])
    if raster_path:
        messagebox.showinfo("OK", "Raster cargado correctamente")

# ================================
# Limpieza de datos
# ================================
def clean_data(df_input, lat, lon, date, target):
    df_clean = df_input[[lat, lon, date, target]].copy()

    df_clean.columns = ["lat", "lon", "fecha", "target"]

    # Coordenadas
    df_clean["lat"] = (
        df_clean["lat"].astype(str).str.replace(",", ".", regex=False)
    )
    df_clean["lon"] = (
        df_clean["lon"].astype(str).str.replace(",", ".", regex=False)
    )

    df_clean["lat"] = pd.to_numeric(df_clean["lat"], errors="coerce")
    df_clean["lon"] = pd.to_numeric(df_clean["lon"], errors="coerce")

    # Variable objetivo
    df_clean["target"] = (
        df_clean["target"].astype(str).str.replace(",", ".", regex=False)
    )
    df_clean["target"] = pd.to_numeric(df_clean["target"], errors="coerce")

    # Fecha
    df_clean["fecha"] = pd.to_datetime(
        df_clean["fecha"], errors="coerce", dayfirst=True
    )

    df_clean = df_clean.dropna()

    return df_clean.sort_values(by="fecha")

# ================================
# Extracción
# ================================
def run_extraction():
    global df, raster_path

    if df is None:
        messagebox.showerror("Error", "Carga un CSV primero")
        return

    if raster_path is None:
        messagebox.showerror("Error", "Carga un raster primero")
        return

    if not combo_lat.get() or not combo_lon.get() or not combo_date.get() or not combo_target.get():
        messagebox.showerror("Error", "Selecciona lat, lon, fecha y concentración")
        return

    try:
        # 1. Limpieza
        df_clean = clean_data(
            df,
            combo_lat.get(),
            combo_lon.get(),
            combo_date.get(),
            combo_target.get(),
        )

        print("Filas después de limpieza:", len(df_clean))

        # 2. Puntos únicos
        df_unique = df_clean[["lat", "lon"]].drop_duplicates()
        print("Puntos únicos:", len(df_unique))

        # 3. Validar contra raster
        import rasterio

        with rasterio.open(raster_path) as src:
            bounds = src.bounds

        df_unique = df_unique[
            (df_unique["lon"] >= bounds.left)
            & (df_unique["lon"] <= bounds.right)
            & (df_unique["lat"] >= bounds.bottom)
            & (df_unique["lat"] <= bounds.top)
        ]

        print("Puntos dentro del raster:", len(df_unique))

        if df_unique.empty:
            messagebox.showerror("Error", "Ningún punto cae dentro del raster")
            return

        # 4. Extracción
        df_bands = extract_values(raster_path, df_unique)
        print("Bandas extraídas:", len(df_bands))

        # 5. Merge
        df_result = df_clean.merge(df_bands, on=["lat", "lon"], how="left")
        print(df_result.head())

        # 6. Guardar
        save_path = filedialog.asksaveasfilename(defaultextension=".csv")
        if save_path:
            df_result.to_csv(save_path, index=False)

        messagebox.showinfo("OK", "Extracción completada")

    except Exception as e:
        messagebox.showerror("Error", str(e))

# ================================
# analisis imagenes crudas
# ================================
def run_analysis():
    global df

    if df is None:
        messagebox.showerror("Error", "Carga el CSV primero")
        return

    if not combo_lat.get() or not combo_lon.get() or not combo_date.get():
        messagebox.showerror("Error", "Selecciona lat, lon y fecha")
        return

    folder = filedialog.askdirectory()
    if not folder:
        return

    try:
        # ===============================
        # 1. LIMPIAR DATOS
        # ===============================
        df_clean = clean_data(
            df,
            combo_lat.get(),
            combo_lon.get(),
            combo_date.get(),
            combo_target.get(),
        )

        print("Total registros:", len(df_clean))

        # ===============================
        # 2. PUNTOS ÚNICOS
        # ===============================
        df_points = df_clean[["lat", "lon"]].drop_duplicates()

        print("Puntos únicos:", len(df_points))

        # visualizar puntos
        plot_points_map(df_points)

        # ===============================
        # 3. ANALIZAR IMÁGENES
        # ===============================
        results = analyze_folder(folder, df_points, show_plots=True)

        if not results:
            messagebox.showwarning("Aviso", "Ninguna imagen contiene tus puntos")
            return

        # ===============================
        # 4. DEBUG ÚTIL
        # ===============================
        valid = len(results)

        print("\n=== RESULTADOS ===")
        print("Imágenes válidas:", valid)

        for r in results:
            print(r)

        # ===============================
        # 5. RESUMEN
        # ===============================
        df_res = pd.DataFrame(results)

        if not df_res.empty:
            print("\n=== RESUMEN ===")

            # evitar error de tipos
            numeric_cols = ["red_mean", "nir_mean"]
            numeric_cols = [c for c in numeric_cols if c in df_res.columns]

            print(df_res.groupby("type")[numeric_cols].mean())

        messagebox.showinfo("OK", f"Análisis completado\nImágenes válidas: {valid}")

    except Exception as e:
        messagebox.showerror("Error", str(e))
# ================================
# Test limpieza
# ================================
def test_clean():
    if df is None:
        messagebox.showerror("Error", "Carga un CSV primero")
        return

    if not combo_lat.get() or not combo_lon.get() or not combo_date.get() or not combo_target.get():
        messagebox.showerror("Error", "Selecciona lat, lon, fecha y concentración")
        return

    df_clean = clean_data(
        df,
        combo_lat.get(),
        combo_lon.get(),
        combo_date.get(),
        combo_target.get(),
    )

    print(df_clean.head())
    messagebox.showinfo("OK", "Datos limpiados (ver consola)")

# ================================
# UI
# ================================
tk.Button(root, text="Cargar CSV", command=load_csv).pack()
tk.Button(root, text="Cargar Raster", command=load_raster).pack()
tk.Button(root, text="Analizar imágenes", command=run_analysis).pack()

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

tk.Button(root, text="Probar limpieza", command=test_clean).pack()
tk.Button(root, text="Ejecutar extracción", command=run_extraction).pack()

root.mainloop()