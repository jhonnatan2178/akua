def generate_acolite_settings(scene_type, metadata=None):
    
    base = {
        "aerosol_correction": "dark_spectrum",
        "glint_correction": True,
        "turbidity_mode": "auto",
    }

    # =========================
    # 1. SEGÚN TIPO DE ESCENA
    # =========================
    if scene_type == "water":
        base["turbidity_mode"] = True

    elif scene_type == "vegetation":
        base["turbidity_mode"] = False

    elif scene_type == "mixed":
        base["turbidity_mode"] = "auto"

    # =========================
    # 2. AJUSTE POR METADATA
    # =========================
    if metadata is not None:

        sun_zenith = metadata.get("sun_zenith")

        if sun_zenith is not None:

            # 🔥 mucha inclinación solar → más corrección atmosférica
            if sun_zenith > 60:
                base["aerosol_correction"] = "exponential"

            elif sun_zenith < 30:
                base["aerosol_correction"] = "dark_spectrum"

    return base

def generate_acolite_settings(scene_type, metadata):

    settings = {
        "l2w_parameters": "rhos_*",
        "aerosol_correction": "dark_spectrum",
        "glint_correction": "True"
    }

    if scene_type == "turbid_water":
        settings["turbidity_mode"] = "auto"

    return settings