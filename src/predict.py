
import joblib
import pandas as pd


# Load trained model
model = joblib.load("models/fraud_model.pkl")


def predict_transaction(transaction):

    # Convert input into DataFrame
    data = pd.DataFrame([transaction])

    # Predict transaction
    prediction = model.predict(data)[0]

    # Get fraud probability
    probability = model.predict_proba(data)[0][1]

    if prediction == 1:
        result = "FRAUDULENT TRANSACTION"
    else:
        result = "LEGITIMATE TRANSACTION"

    return {
        "prediction": result,
        "fraud_probability": round(probability * 100, 2)
    }


if __name__ == "__main__":

    # Example transaction
    sample = {
        "Time": 10000,
        "Amount": 150,
        **{f"V{i}": 0.0 for i in range(1, 29)}
    }

    result = predict_transaction(sample)

    print(result)
