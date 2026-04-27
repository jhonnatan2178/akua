def compute_indices(ds):
    ds["ndwi"] = (ds["green"] - ds["nir"]) / (ds["green"] + ds["nir"])
    return ds