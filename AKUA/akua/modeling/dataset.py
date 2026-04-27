import pandas as pd
import numpy as np


def build_dataset(df_samples):

    df = df_samples.copy()

    # =============================
    # LIMPIEZA
    # =============================
    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna()

    # =============================
    # FILTROS (ajusta según tu caso)
    # =============================
    df = df[df["SPM"] > 0]
    df = df[df["TURB"] > 0]

    # =============================
    # LOG SCALE (MUY IMPORTANTE)
    # =============================
    df["target_log"] = np.log1p(df["target"])

    # =============================
    # FEATURES
    # =============================
    features = ["SPM", "CHL", "TURB"]

    X = df[features]
    y = df["target_log"]

    return X, y, df