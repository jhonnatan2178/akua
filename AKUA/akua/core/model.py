import joblib

def predict(df):
    model = joblib.load("model/ann_model.pkl")

    X = df[[col for col in df.columns if "B" in col]]
    y_pred = model.predict(X)

    df["prediction"] = y_pred
    return df