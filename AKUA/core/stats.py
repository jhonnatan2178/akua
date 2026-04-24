import numpy as np

def compute_stats(red, nir):

    if red is None or nir is None:
        return None

    stats = {
        "red_mean": np.nanmean(red),
        "red_std": np.nanstd(red),
        "nir_mean": np.nanmean(nir),
        "nir_std": np.nanstd(nir),
    }

    # 🔥 NDWI (muy útil para agua)
    ndwi = (nir - red) / (nir + red)
    stats["ndwi_mean"] = np.nanmean(ndwi)

    return stats