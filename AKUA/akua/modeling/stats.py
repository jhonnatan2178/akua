from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import numpy as np


def evaluate(model, X_test, y_test):

    pred = model.predict(X_test)

    r2 = r2_score(y_test, pred)
    rmse = np.sqrt(mean_squared_error(y_test, pred))
    mae = mean_absolute_error(y_test, pred)

    return {
        "R2": r2,
        "RMSE": rmse,
        "MAE": mae
    }