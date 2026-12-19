
import os
import numpy as np
import pandas as pd

BANK_FILES = {
    "Alpha": "data/banks/alpha.csv",
    "Beta": "data/banks/beta.csv",
    "Gamma": "data/banks/gamma.csv",
    "Delta": "data/banks/delta.csv",
}

MODEL_PATH = "results/models/global_model.npz"
OUTPUT_PATH = "results/metrics/transaction_risk_scores.csv"

NUMERIC_FEATURES = [
    "step", "amount", "oldbalanceOrg",
    "newbalanceOrig", "oldbalanceDest", "newbalanceDest"
]

TRANSACTION_TYPES = [
    "CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"
]

SAMPLE_SIZE = 5000
THRESHOLD = 0.5


def sigmoid(z):
    z = np.clip(z, -500, 500)
    return 1.0 / (1.0 + np.exp(-z))


def make_features(data):
    numeric = data[NUMERIC_FEATURES].fillna(0).to_numpy(dtype=np.float64)
    numeric = np.maximum(numeric, 0)
    numeric = np.log1p(numeric)

    numeric[:, 0] /= 10.0
    numeric[:, 1:] /= 15.0

    categories = np.zeros((len(data), len(TRANSACTION_TYPES)))
    type_values = data["type"].astype(str).to_numpy()

    for index, transaction_type in enumerate(TRANSACTION_TYPES):
        categories[:, index] = (
            type_values == transaction_type
        ).astype(float)

    intercept = np.ones((len(data), 1))

    return np.concatenate(
        [numeric, categories, intercept], axis=1
    )


def main():
    os.makedirs("results/metrics", exist_ok=True)

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            "Global model not found. Run src/server.py first."
        )

    model = np.load(MODEL_PATH)
    weights = model["weights"]

    results = []

    print("\n====================================")
    print("GLOBAL FRAUD RISK SCORING")
    print("====================================")

    for bank_name, path in BANK_FILES.items():
        print(f"\nScoring {bank_name}...")

        data = pd.read_csv(
            path,
            usecols=NUMERIC_FEATURES + ["type", "isFraud"]
        )

        data = data.sample(
            n=min(SAMPLE_SIZE, len(data)),
            random_state=42
        ).reset_index(drop=True)

        X = make_features(data)

        if X.shape[1] != len(weights):
            raise ValueError(
                f"Feature mismatch for {bank_name}: "
                f"{X.shape[1]} features, {len(weights)} weights."
            )

        probabilities = sigmoid(X @ weights)

        output = pd.DataFrame({
            "bank": bank_name,
            "transaction_number": np.arange(1, len(data) + 1),
            "fraud_probability": probabilities,
            "predicted_risk": np.where(
                probabilities >= THRESHOLD, "HIGH", "LOW"
            ),
            "actual_fraud": data["isFraud"].to_numpy()
        })

        results.append(output)

        high_risk = int((probabilities >= THRESHOLD).sum())

        print(f"Transactions scored: {len(data):,}")
        print(f"High-risk transactions: {high_risk:,}")

    final = pd.concat(results, ignore_index=True)

    final.to_csv(OUTPUT_PATH, index=False)

    print("\n====================================")
    print("RISK SCORING COMPLETED")
    print("====================================")
    print(f"Saved: {OUTPUT_PATH}")
    print(f"Total transactions scored: {len(final):,}")


if __name__ == "__main__":
    main()
