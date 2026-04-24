import subprocess
import os

def get_real_safe_folder(safe_folder):
    """
    Detecta si existe un .SAFE interno y lo devuelve
    """
    for item in os.listdir(safe_folder):
        inner_path = os.path.join(safe_folder, item)

        if item.endswith(".SAFE") and os.path.isdir(inner_path):
            return inner_path

    return safe_folder


def run_acolite(acolite_exe, safe_folder, settings, output_dir):

    # 🔥 usar SAFE correcto
    safe_folder = get_real_safe_folder(safe_folder)

    os.makedirs(output_dir, exist_ok=True)

    settings_file = os.path.join(output_dir, "acolite_settings.txt")

    with open(settings_file, "w") as f:
        f.write(f"inputfile={safe_folder}\n")
        f.write(f"output={output_dir}\n")

        for k, v in settings.items():
            f.write(f"{k}={v}\n")

    cmd = [acolite_exe, "--cli", "--settings", settings_file]

    print("🚀 Ejecutando ACOLITE en:", safe_folder)

    subprocess.run(cmd, check=True)