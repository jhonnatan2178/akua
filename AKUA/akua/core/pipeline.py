from akua.core.preprocess import run_acolite_local
import os


def run_pipeline(df_match, shp_path, mode="local", safe_path=None):

    print("🚀 PIPELINE AKUA (ACOLITE LOCAL)")

    # =============================
    # VALIDAR MODO
    # =============================
    if mode != "local":
        print("Descarga desactivada (modo standby)")
        return None

    if not safe_path:
        raise ValueError("Debes proporcionar la ruta de imágenes SAFE")

    if not os.path.exists(safe_path):
        raise ValueError("Ruta SAFE no existe")

    # =============================
    # LISTAR SAFE
    # =============================
    safe_files = [f for f in os.listdir(safe_path) if f.endswith(".SAFE")]

    if len(safe_files) == 0:
        raise ValueError("No se encontraron archivos SAFE")

    print(f"SAFE encontrados: {len(safe_files)}")

    # =============================
    #  FILTRAR SOLO LOS MATCH (CLAVE)
    # =============================
    ids = df_match["id"].tolist()

    selected_safe = []

    for f in safe_files:
        for sid in ids:
            if sid in f:
                selected_safe.append(os.path.join(safe_path, f))

    if len(selected_safe) == 0:
        raise ValueError("No hay SAFE que coincidan con los IDs")

    print(f"SAFE seleccionados: {len(selected_safe)}")

    # =============================
    # OUTPUT
    # =============================
    output_dir = "data/processed_acolite"
    os.makedirs(output_dir, exist_ok=True)

    # =============================
    #  ACOLITE (UNO POR UNO)
    # =============================
    print("Ejecutando ACOLITE...")

    for safe in selected_safe:
        print(f"Procesando: {safe}")

        try:
            run_acolite_local(
                input_folder=safe,
                output_folder=output_dir
            )
        except Exception as e:
            print(f"❌ Error en ACOLITE: {e}")

    print("ACOLITE terminado")

    return output_dir