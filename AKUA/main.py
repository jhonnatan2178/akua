import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import pandas as pd

from core.extract_points import extract_values

# Variables globales
df = None
raster_path = None

# Crear ventana
root = tk.Tk()
root.title("Water Quality App")

# ================================
# 📂 Cargar CSV
# ================================
def load_csv():
    global df
    file_path = filedialog.askopenfilename(filetypes=[("CSV files", "*.csv")])
    
    if not file_path:
        return
    
    df = pd.read_csv(file_path, sep=';', encoding='utf-8')

    cols = list(df.columns)

    combo_lat['values'] = cols
    combo_lon['values'] = cols
    combo_date['values'] = cols
    combo_target['values'] = cols
    combo_value['values'] = cols
    combo_var['values'] = cols

    messagebox.showinfo("OK", "CSV cargado correctamente")

# ================================
# 🗺️ Cargar raster
# ================================
def load_raster():
    global raster_path
    raster_path = filedialog.askopenfilename(filetypes=[("GeoTIFF", "*.tif")])
    
    if raster_path:
        messagebox.showinfo("OK", "Raster cargado correctamente")

# ================================
# 🧹 Limpieza de datos
# ================================
def clean_data(df, lat, lon, date, value_col, var_col):
    df = df[[lat, lon, date, value_col, var_col]].copy()

    df.columns = ['lat', 'lon', 'fecha', 'valor', 'variable']

    # Convertir coma decimal
    df['lat'] = df['lat'].astype(str).str.replace(',', '.').astype(float)
    df['lon'] = df['lon'].astype(str).str.replace(',', '.').astype(float)
    df['valor'] = df['valor'].astype(str).str.replace(',', '.').astype(float)

    # Fecha
    df['fecha'] = pd.to_datetime(df['fecha'], errors='coerce', dayfirst=True)

    df = df.dropna()

    # Pivot
    df_pivot = df.pivot_table(
        index=['lat', 'lon', 'fecha'],
        columns='variable',
        values='valor',
        aggfunc='mean'
    ).reset_index()

    df_pivot.columns.name = None
    df_pivot = df_pivot.sort_values(by='fecha')

    return df_pivot

# ================================
# ⚡ Extracción optimizada
# ================================
def run_extraction():
    global df, raster_path

    if df is None:
        messagebox.showerror("Error", "Carga un CSV primero")
        return

    if raster_path is None:
        messagebox.showerror("Error", "Carga un raster primero")
        return

    try:
        # 🔹 Limpiar datos
        df_clean = clean_data(
            df,
            combo_lat.get(),
            combo_lon.get(),
            combo_date.get(),
            combo_value.get(),
            combo_var.get()
        )

        print("Filas después de limpieza:", len(df_clean))

        # 🔥 EXTRA CLAVE: puntos únicos
        df_unique = df_clean[['lat', 'lon']].drop_duplicates()

        print("Puntos únicos:", len(df_unique))

        # 🔹 Extraer valores SOLO una vez por punto
        df_bands = extract_values(raster_path, df_unique)

        print("Bandas extraídas:", len(df_bands))

        # 🔹 Merge para recuperar estructura original
        df_result = df_clean.merge(df_bands, on=['lat', 'lon'], how='left')

        print(df_result.head())

        # 🔹 Guardar resultado
        save_path = filedialog.asksaveasfilename(defaultextension=".csv")
        if save_path:
            df_result.to_csv(save_path, index=False)

        messagebox.showinfo("OK", "Extracción completada")

    except Exception as e:
        messagebox.showerror("Error", str(e))

# ================================
# 🧪 Test limpieza
# ================================
def test_clean():
    if df is None:
        messagebox.showerror("Error", "Carga un CSV primero")
        return

    df_clean = clean_data(
        df,
        combo_lat.get(),
        combo_lon.get(),
        combo_date.get(),
        combo_value.get(),
        combo_var.get()
    )

    print(df_clean.head())
    messagebox.showinfo("OK", "Datos limpiados (ver consola)")

# ================================
# 🎛️ UI
# ================================
tk.Button(root, text="Cargar CSV", command=load_csv).pack()
tk.Button(root, text="Cargar Raster", command=load_raster).pack()

tk.Label(root, text="Latitud").pack()
combo_lat = ttk.Combobox(root)
combo_lat.pack()

tk.Label(root, text="Longitud").pack()
combo_lon = ttk.Combobox(root)
combo_lon.pack()

tk.Label(root, text="Fecha").pack()
combo_date = ttk.Combobox(root)
combo_date.pack()

tk.Label(root, text="Variable objetivo").pack()
combo_target = ttk.Combobox(root)
combo_target.pack()

tk.Label(root, text="Columna valor").pack()
combo_value = ttk.Combobox(root)
combo_value.pack()

tk.Label(root, text="Columna variable").pack()
combo_var = ttk.Combobox(root)
combo_var.pack()

tk.Button(root, text="Probar limpieza", command=test_clean).pack()
tk.Button(root, text="Ejecutar extracción", command=run_extraction).pack()

# Ejecutar app
root.mainloop()