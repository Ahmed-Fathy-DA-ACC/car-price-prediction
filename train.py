"""Train the car price model (same steps as the notebook) and save it to model.joblib.

Usage:  python train.py                      (CSV in the same folder)
        python train.py path/to/file.csv
"""
import sys

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Lasso
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

CATEGORICAL = ["Make", "Model", "Fuel Type", "Transmission"]
NUMERICAL = ["Year", "Engine Size", "Mileage"]

csv_path = sys.argv[1] if len(sys.argv) > 1 else "Car_Price_Prediction.csv"
data = pd.read_csv(csv_path).dropna().drop_duplicates()

X = data[CATEGORICAL + NUMERICAL]
y = data["Price"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=33)

# Preprocessing and model are saved together, so the app applies the same encoding
pipeline = Pipeline([
    ("preprocessor", ColumnTransformer(
        [("car", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL)],
        remainder="passthrough",
    )),
    ("lasso", Lasso(alpha=1.0, random_state=33)),
])
pipeline.fit(X_train, y_train)

y_pred = pipeline.predict(X_test)
metrics = {
    "MAE": mean_absolute_error(y_test, y_pred),
    "MSE": mean_squared_error(y_test, y_pred),
    "R2": r2_score(y_test, y_pred),
}
for name, value in metrics.items():
    print(f"{name}: {value:.3f}")

joblib.dump({
    "pipeline": pipeline,
    "options": {col: sorted(data[col].unique().tolist()) for col in CATEGORICAL},
    "ranges": {col: (data[col].min().item(), data[col].max().item()) for col in NUMERICAL},
    "metrics": metrics,
}, "model.joblib")
print("Saved model.joblib")
