import subprocess
import os
import glob
import sys

# =============================
# DEBUG ENTORNO
# =============================
print("[INFO] Python:", sys.executable)

# =============================
# CONFIGURAR GDAL (CRÍTICO)
# =============================
conda_prefix = os.environ.get("CONDA_PREFIX")

if conda_prefix:
    os.environ["GDAL_DRIVER_PATH"] = os.path.join(
        conda_prefix, "Library", "lib", "gdalplugins"
    )
    os.environ["GDAL_DATA"] = os.path.join(
        conda_prefix, "Library", "share", "gdal"
    )

# =============================
# VALIDAR JP2
# =============================
from osgeo import gdal

driver = gdal.GetDriverByName("JP2OpenJPEG")
print("[INFO] Driver JP2:", driver)

if driver is None:
    raise RuntimeError(
        "GDAL no tiene soporte JP2. Ejecuta:\n"
        "conda install -c conda-forge gdal libgdal-jp2openjpeg"
    )

# =============================
# FUNCIÓN PRINCIPAL
# =============================
def run_acolite_local(input_folder, output_folder):

    # 🔥 ruta raíz de ACOLITE
    acolite_root = r"C:\Users\Jhonnatan\akua\AKUA\EXTERNAL\acolite-main\acolite-main"

    launch_script = os.path.join(acolite_root, "launch_acolite.py")

    if not os.path.exists(launch_script):
        raise ValueError(f"No se encontró launch_acolite.py en: {launch_script}")

    # =============================
    # VALIDACIONES
    # =============================
    if not os.path.exists(input_folder):
        raise ValueError(f"Input folder no existe: {input_folder}")

    os.makedirs(output_folder, exist_ok=True)

    safe_files = glob.glob(os.path.join(input_folder, "*.SAFE"))

    if len(safe_files) == 0:
        raise ValueError("No se encontraron archivos .SAFE")

    print(f"[INFO] SAFE encontrados: {len(safe_files)}")

    # =============================
    # LOOP POR SAFE (MÁS ESTABLE)
    # =============================
    for safe in safe_files:

        print("\n====================================")
        print(f"[INFO] Procesando: {safe}")

        # =============================
        # SETTINGS POR ESCENA
        # =============================
        settings = f"""
inputfile={safe}
output={output_folder}
region_name=CGSM

# ATM CORRECTION
atmospheric_correction=True
aerosol_correction=dark_spectrum

# WATER PRODUCTS
l2w_parameters=spm_nechad2016,chl_oc3,turbidity_nechad2009

# MASKS
l2w_mask_wave=1600
l2w_mask_threshold=0.0215
l2w_mask_negative_rhow=True
l2w_mask_cirrus=True
l2w_mask_cirrus_threshold=0.005
l2w_mask_smooth=True

# RESOLUTION
s2_target_res=60

# DSF (KEY FOR TURBID WATERS)
dsf_aot_estimate=tiled
dsf_spectrum_option=intercept
dsf_model_selection=min_drmsd
dsf_filter_toa=True
dsf_filter_percentile=5

# OUTPUT
rgb_rhos=True
"""

        settings_file = os.path.join(output_folder, "acolite_settings.txt")

        with open(settings_file, "w") as f:
            f.write(settings)

        # =============================
        # EJECUCIÓN
        # =============================
        cmd = [
            sys.executable,
            launch_script,
            "--cli",
            "--settings",
            settings_file
        ]

        print("[INFO] Ejecutando ACOLITE...")
        print("[CMD]", " ".join(cmd))

        try:
            result = subprocess.run(cmd, capture_output=True, text=True)

            print("\n--- STDOUT ---")
            print(result.stdout)

            print("\n--- STDERR ---")
            print(result.stderr)

            if result.returncode != 0:
                print(f"[ERROR] Falló procesamiento: {safe}")
                continue

            print("[OK] Escena procesada correctamente")

        except Exception as e:
            print(f"[ERROR] Exception con {safe}: {e}")

    print("\n[OK] ACOLITE finalizado para todas las escenas")