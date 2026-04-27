from akua.modeling.dataset import build_dataset
from akua.modeling.ml import train_rf
from akua.modeling.stats import evaluate

import pandas as pd

# =============================
# CARGAR DATA
# =============================
df = pd.read_csv("samples_acolite.csv")

# =============================
# DATASET
# =============================
X, y, df_clean = build_dataset(df)

# =============================
# MODELO
# =============================
model, X_test, y_test = train_rf(X, y)

# =============================
# MÉTRICAS
# =============================
metrics = evaluate(model, X_test, y_test)

print("\nResultados:")
for k, v in metrics.items():
    print(f"{k}: {v:.4f}")