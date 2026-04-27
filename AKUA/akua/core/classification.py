def classify_scene(stats):

    if stats["nir_mean"] < 0.02:
        return "clear_water"

    elif stats["red_mean"] > stats["nir_mean"]:
        return "turbid_water"

    elif stats["nir_mean"] > 0.1:
        return "vegetation"

    else:
        return "mixed"