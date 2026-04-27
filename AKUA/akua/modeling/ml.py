from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split


def train_rf(X, y):

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = RandomForestRegressor(
        n_estimators=300,
        max_depth=10,
        random_state=42
    )

    model.fit(X_train, y_train)

    return model, X_test, y_test