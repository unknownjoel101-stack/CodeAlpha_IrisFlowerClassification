"""
Predict the species of an Iris flower using the saved model.

Usage (from project root):
    python src/predict.py 5.1 3.5 1.4 0.2
    (sepal_length sepal_width petal_length petal_width, all in cm)
"""
import sys
from pathlib import Path

import joblib
import pandas as pd

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "iris_model.joblib"
FEATURES = ["sepal_length", "sepal_width", "petal_length", "petal_width"]


def main() -> None:
    if len(sys.argv) != 5:
        sys.exit("Usage: python src/predict.py <sepal_length> <sepal_width> "
                 "<petal_length> <petal_width>")
    if not MODEL_PATH.exists():
        sys.exit("Model not found. Run `python src/iris_classification.py` first.")

    values = [float(v) for v in sys.argv[1:]]
    model = joblib.load(MODEL_PATH)
    X = pd.DataFrame([values], columns=FEATURES)
    pred = model.predict(X)[0]
    print(f"Predicted species: {pred}")
    if hasattr(model, "predict_proba"):
        for cls, p in zip(model.classes_, model.predict_proba(X)[0]):
            print(f"  {cls:<12} {p:.2%}")


if __name__ == "__main__":
    main()
