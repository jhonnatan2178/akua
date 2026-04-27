import os
import zipfile
import numpy as np
import geopandas as gpd
from shapely.geometry import Point
import rasterio
import matplotlib.pyplot as plt

from akua.core.classification import classify_scene
from core.acolite_config import generate_acolite_settings
from core.acolite_runner import run_acolite

# =====================================================
# DESCOMPRIMIR SAFE
# =====================================================
def unzip_safe(zip_path):

    extract_path = zip_path.replace(".zip", "")

    if not os.path.exists(extract_path):
        print(f"📦 Extrayendo: {zip_path}")
        with zipfile.ZipFile(zip_path, 'r') as z:
            z.extractall(extract_path)

    return extract_path


# =====================================================
# BUSCAR BANDAS
# =====================================================
def find_band(safe_folder, band):

    for root, dirs, files in os.walk(safe_folder):
        if "IMG_DATA" in root:
            for f in files:
                if band in f and f.endswith(".jp2"):
                    return os.path.join(root, f)

    return None


# =====================================================
# LEER METADATA (SUN ZENITH)
# =====================================================
def read_metadata_safe(safe_folder):

    import xml.etree.ElementTree as ET

    for root, dirs, files in os.walk(safe_folder):
        for f in files:
            if f.startswith("MTD_TL") and f.endswith(".xml"):

                xml_path = os.path.join(root, f)

                try:
                    tree = ET.parse(xml_path)
                    root_xml = tree.getroot()

                    for elem in root_xml.iter():
                        if "ZENITH_ANGLE" in elem.tag:
                            return {"sun_zenith": float(elem.text)}

                except:
                    return {}

    return {}


# =====================================================
# SAMPLE EN PUNTOS (CLAVE)
# =====================================================
def compute_stats_points_safe(safe_folder, df_points, show_plot=False):

    red_path = find_band(safe_folder, "B04")
    nir_path = find_band(safe_folder, "B08")

    if red_path is None or nir_path is None:
        print("⚠️ Bandas no encontradas")
        return None

    def sample_band(path):

        with rasterio.open(path) as src:

            gdf = gpd.GeoDataFrame(
                df_points,
                geometry=[Point(xy) for xy in zip(df_points["lon"], df_points["lat"])],
                crs="EPSG:4326"
            )

            gdf = gdf.to_crs(src.crs)

            coords = [(geom.x, geom.y) for geom in gdf.geometry]

            samples = list(src.sample(coords))
            values = np.array([s[0] for s in samples], dtype=float)

            values[values == 0] = np.nan
            values = values / 10000.0

            return values

    red_vals = sample_band(red_path)
    nir_vals = sample_band(nir_path)

    print("Red válidos:", np.sum(~np.isnan(red_vals)))
    print("NIR válidos:", np.sum(~np.isnan(nir_vals)))

    if red_vals is None or nir_vals is None:
        return None

    if np.all(np.isnan(red_vals)) or np.all(np.isnan(nir_vals)):
        print("⚠️ Todos NaN")
        return None

    stats = {
        "red_mean": float(np.nanmean(red_vals)),
        "red_std": float(np.nanstd(red_vals)),
        "nir_mean": float(np.nanmean(nir_vals)),
        "nir_std": float(np.nanstd(nir_vals)),
    }

    # =========================
    # GRÁFICOS (OPCIONAL)
    # =========================
    if show_plot:

        mask = (~np.isnan(red_vals)) & (~np.isnan(nir_vals))

        valid_red = red_vals[mask]
        valid_nir = nir_vals[mask]
    else:
        fig = plt.figure(figsize=(12,5))

        plt.subplot(1,3,1)
        plt.hist(valid_red, bins=30)
        plt.title("Red Reflectance")

        plt.subplot(1,3,2)
        plt.hist(valid_nir, bins=30)
        plt.title("NIR Reflectance")

        plt.subplot(1,3,3)
        plt.scatter(valid_red, valid_nir, alpha=0.6)
        plt.xlabel("Red")
        plt.ylabel("NIR")
        plt.title("Red vs NIR")

        plt.suptitle(os.path.basename(safe_folder))
        plt.tight_layout()

        stats["figure"] = fig  

    return stats


def analyze_folder(folder, df_points, show_plots=False):

    results = []
    processed = set()

    acolite_exe = r"H:\akua\acolite_py_win\dist\acolite\acolite.exe"

    for item in os.listdir(folder):

        full_path = os.path.join(folder, item)
        safe_folder = None
        base_name = None

        # =========================
        # CASO 1: carpeta .SAFE
        # =========================
        if item.endswith(".SAFE") and os.path.isdir(full_path):

            base_name = item.replace(".SAFE", "")
            if base_name in processed:
                continue

            safe_folder = full_path
            processed.add(base_name)

        # =========================
        # CASO 2: archivo .SAFE.zip
        # =========================
        elif item.endswith(".SAFE.zip"):

            base_name = item.replace(".SAFE.zip", "")
            if base_name in processed:
                continue

            if not zipfile.is_zipfile(full_path):
                print(f"⚠️ ZIP inválido: {item}")
                continue

            safe_folder = unzip_safe(full_path)
            processed.add(base_name)

        else:
            continue

        # =========================
        # VALIDACIÓN
        # =========================
        if safe_folder is None or not os.path.exists(safe_folder):
            print(f"⚠️ No se pudo usar: {item}")
            continue

        print(f"\n🛰️ Procesando: {item}")

        try:
            # =========================
            # 1. METADATA
            # =========================
            metadata = read_metadata_safe(safe_folder) or {}

            # =========================
            # 2. STATS EN PUNTOS
            # =========================
            stats = compute_stats_points_safe(
                safe_folder,
                df_points,
                show_plot=show_plots
            )

            if stats is None:
                print("⚠️ Sin datos válidos")
                continue

            # =========================
            # 3. GUARDAR GRÁFICOS
            # =========================
            if show_plots and "figure" in stats:

                plots_dir = os.path.join(folder, "plots")
                os.makedirs(plots_dir, exist_ok=True)

                fig_path = os.path.join(plots_dir, base_name + ".png")

                try:
                    stats["figure"].savefig(fig_path, dpi=120)
                    plt.close(stats["figure"])
                except Exception as e:
                    print(f"⚠️ Error guardando gráfico: {e}")

            # =========================
            # 4. CLASIFICACIÓN
            # =========================
            scene_type = classify_scene(stats)

            # =========================
            # 5. CONFIG ACOLITE
            # =========================
            settings = generate_acolite_settings(scene_type, metadata)

            # =========================
            # 6. EJECUTAR ACOLITE 🔥
            # =========================
            output_dir = os.path.join(folder, "acolite_output", base_name)

            run_acolite(
                acolite_exe,
                safe_folder,
                settings,
                output_dir
            )

            # =========================
            # 7. RESULTADOS
            # =========================
            results.append({
                "file": item,
                "type": scene_type,
                "red_mean": stats.get("red_mean"),
                "nir_mean": stats.get("nir_mean"),
                "sun_zenith": metadata.get("sun_zenith"),
                "settings": settings
            })

        except Exception as e:
            print(f"❌ Error en {item}: {e}")
            continue

    # =========================
    # RESUMEN FINAL
    # =========================
    print("\n=== RESUMEN FINAL ===")
    print(f"Imágenes válidas: {len(results)}")

    # =========================
    # EXPORTAR RESULTADOS
    # =========================
    if results:

        df_res = pd.DataFrame(results)

        print("\n=== RESUMEN POR TIPO ===")
        print(df_res.groupby("type")[["red_mean", "nir_mean"]].mean())

        out_csv = os.path.join(folder, "analysis_results.csv")
        df_res.to_csv(out_csv, index=False)

        print(f"\n📁 Resultados guardados en: {out_csv}")

    return results