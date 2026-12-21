"""Rebuild the selected Assignment 1 pipeline and verify it before export."""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

ROOT = Path(__file__).resolve().parent
NUMERIC = ["age", "bmi", "children"]
CATEGORIES = ["sex", "smoker", "region"]
FIELDS = NUMERIC + CATEGORIES


def split_data():
    data = pd.read_csv(ROOT / "insurance.csv").drop_duplicates()
    development, test = train_test_split(data, test_size=0.2, random_state=42)
    # Preserve the original calibration set even though the API serves point estimates.
    train, calibration = train_test_split(development, test_size=0.2, random_state=43)
    if (len(train), len(calibration), len(test)) != (855, 214, 268):
        raise ValueError("Check that insurance.csv matches Assignment 1.")
    return train, test


def fit_model(train):
    encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    prepare = ColumnTransformer([
        ("numbers", "passthrough", NUMERIC),
        ("categories", encoder, CATEGORIES),
    ])
    forest = RandomForestRegressor(
        n_estimators=100, max_depth=5, min_samples_leaf=5, random_state=42
    )
    model = Pipeline([
        ("features", "passthrough"), ("prepare", prepare), ("model", forest)
    ])
    return model.fit(train[FIELDS], train["charges"])


if __name__ == "__main__":
    train, test = split_data()
    model = fit_model(train)
    predictions = model.predict(test[FIELDS])
    actual = test["charges"]
    scores = [mean_absolute_error(actual, predictions),
              root_mean_squared_error(actual, predictions),
              r2_score(actual, predictions)]
    print("Held-out MAE, RMSE, R2:", np.round(scores, 2))
    np.testing.assert_array_equal(np.round(scores, 2), [2368.30, 4240.40, 0.90])

    # Check the round trip before replacing an existing model.
    temporary = ROOT / "candidate.joblib"
    joblib.dump(model, temporary, compress=3)
    np.testing.assert_allclose(joblib.load(temporary).predict(test[FIELDS]), predictions)
    temporary.replace(ROOT / "model.joblib")
    print("Saved model.joblib")
