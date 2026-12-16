
import joblib
import pandas as pd
from pathlib import Path

# Project directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Model location
MODEL_PATH = BASE_DIR / "models" / "fraud_model.pkl"

# Credit card dataset features
FEATURE_COLUMNS = (
    ["Time"]
    + [f"V{i}" for i in range(1, 29)]
    + ["Amount"]
)


def load_model():
    """Load the trained XGBoost model."""

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found at: {MODEL_PATH}"
        )

    return joblib.load(MODEL_PATH)


def predict_transactions(df):
    """Predict multiple credit card transactions."""

    model = load_model()

    # Check required columns
    missing = [
        col for col in FEATURE_COLUMNS
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing columns: {missing}"
        )

    # Prepare features in training order
    X = df[FEATURE_COLUMNS].copy()

    # Check missing and invalid values
    X = X.apply(pd.to_numeric, errors="coerce")

    if X.isnull().any().any():
        raise ValueError(
            "Transaction data contains missing or invalid values."
        )

    # Predict all transactions together
    predictions = model.predict(X)

    # Get fraud probabilities
    probabilities = model.predict_proba(X)[:, 1]

    # Prepare results
    results = pd.DataFrame({
        "prediction": [
            "FRAUDULENT TRANSACTION"
            if prediction == 1
            else "LEGITIMATE TRANSACTION"
            for prediction in predictions
        ],
        "fraud_probability": probabilities,
        "confidence_percentage": probabilities * 100
    })

    return results


def predict_transaction(transaction):
    """Predict a single transaction."""

    df = pd.DataFrame([transaction])

    return predict_transactions(df).iloc[0].to_dict()
