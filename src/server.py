import os
import numpy as np
import pandas as pd

# ---------------- CONFIGURATION ----------------

BANK_FILES = {
    "Alpha": "data/banks/alpha.csv",
    "Beta": "data/banks/beta.csv",
    "Gamma": "data/banks/gamma.csv",
    "Delta": "data/banks/delta.csv",
}

MAX_LEGITIMATE = 50000
CHUNK_SIZE = 100000
ROUNDS = 8
LOCAL_EPOCHS = 2
LEARNING_RATE = 0.05
RANDOM_SEED = 42

NUMERIC_FEATURES = [
    "step", "amount", "oldbalanceOrg",
    "newbalanceOrig", "oldbalanceDest", "newbalanceDest"
]

TRANSACTION_TYPES = [
    "CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"
]

FEATURE_COUNT = len(NUMERIC_FEATURES) + len(TRANSACTION_TYPES) + 1


# ---------------- DATA PREPARATION ----------------

def load_bank_sample(path, bank_name):
    print(f"\nLoading {bank_name} data...")

    legitimate_sample = pd.DataFrame()
    fraud_parts = []
    legitimate_seen = 0

    columns = NUMERIC_FEATURES + ["type", "isFraud"]

    for chunk in pd.read_csv(path, usecols=columns, chunksize=CHUNK_SIZE):
        fraud = chunk[chunk["isFraud"] == 1]
        legitimate = chunk[chunk["isFraud"] == 0]

        if not fraud.empty:
            fraud_parts.append(fraud)

        if not legitimate.empty:
            legitimate_seen += len(legitimate)

            # Keep a random sample of legitimate transactions.
            combined = pd.concat(
                [legitimate_sample, legitimate],
                ignore_index=True
            )

            legitimate_sample = combined.sample(
                n=min(MAX_LEGITIMATE, len(combined)),
                random_state=RANDOM_SEED
            ).reset_index(drop=True)

    fraud_sample = (
        pd.concat(fraud_parts, ignore_index=True)
        if fraud_parts else pd.DataFrame(columns=columns)
    )

    data = pd.concat(
        [legitimate_sample, fraud_sample],
        ignore_index=True
    ).sample(frac=1, random_state=RANDOM_SEED).reset_index(drop=True)

    print(f"{bank_name}: {len(data):,} sampled transactions")
    print(f"Fraud cases: {(data['isFraud'] == 1).sum():,}")

    return data


def make_features(data):
    numeric = data[NUMERIC_FEATURES].fillna(0).to_numpy(dtype=np.float64)
    numeric = np.maximum(numeric, 0)

    # Shared transformation: every institution uses exactly the same rules.
    numeric = np.log1p(numeric)
    numeric[:, 0] /= 10.0
    numeric[:, 1:] /= 15.0

    categories = np.zeros((len(data), len(TRANSACTION_TYPES)))

    type_values = data["type"].astype(str).to_numpy()
    for index, transaction_type in enumerate(TRANSACTION_TYPES):
        categories[:, index] = (type_values == transaction_type).astype(float)

    intercept = np.ones((len(data), 1))

    X = np.concatenate([numeric, categories, intercept], axis=1)
    y = data["isFraud"].to_numpy(dtype=np.float64)

    return X, y


# ---------------- LOGISTIC REGRESSION ----------------

def sigmoid(z):
    z = np.clip(z, -30, 30)
    return 1.0 / (1.0 + np.exp(-z))


def train_local_model(X, y, starting_weights):
    weights = starting_weights.copy()

    positive_count = max(np.sum(y == 1), 1)
    negative_count = max(np.sum(y == 0), 1)

    # Give fraud examples greater influence because fraud is rare.
    positive_weight = min(negative_count / positive_count, 20.0)

    for _ in range(LOCAL_EPOCHS):
        probabilities = sigmoid(X @ weights)

        sample_weights = np.where(y == 1, positive_weight, 1.0)
        errors = (probabilities - y) * sample_weights

        gradient = (X.T @ errors) / len(y)
        weights -= LEARNING_RATE * gradient

    return weights


# ---------------- EVALUATION ----------------

def evaluate_model(X, y, weights):
    probabilities = sigmoid(X @ weights)
    predictions = (probabilities >= 0.5).astype(int)

    true_positive = np.sum((predictions == 1) & (y == 1))
    false_positive = np.sum((predictions == 1) & (y == 0))
    false_negative = np.sum((predictions == 0) & (y == 1))

    precision = true_positive / max(true_positive + false_positive, 1)
    recall = true_positive / max(true_positive + false_negative, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-12)

    # Average precision (PR-AUC approximation).
    order = np.argsort(-probabilities)
    sorted_y = y[order]
    total_positive = max(np.sum(sorted_y == 1), 1)

    cumulative_tp = np.cumsum(sorted_y == 1)
    cumulative_fp = np.cumsum(sorted_y == 0)

    precisions = cumulative_tp / np.maximum(cumulative_tp + cumulative_fp, 1)
    recalls = cumulative_tp / total_positive

    previous_recalls = np.concatenate([[0], recalls[:-1]])
    pr_auc = np.sum((recalls - previous_recalls) * precisions)

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "pr_auc": pr_auc,
        "fraud_cases": int(np.sum(y == 1)),
        "test_transactions": len(y),
    }


# ---------------- FEDERATED LEARNING ----------------

def main():
    np.random.seed(RANDOM_SEED)
    os.makedirs("results/models", exist_ok=True)
    os.makedirs("results/metrics", exist_ok=True)

    bank_data = {}
    bank_splits = {}

    # Each institution prepares its own local training and test data.
    for bank_name, path in BANK_FILES.items():
        if not os.path.exists(path):
            raise FileNotFoundError(f"Missing dataset: {path}")

        data = load_bank_sample(path, bank_name)
        X, y = make_features(data)

        indices = np.random.permutation(len(y))
        split_point = int(len(y) * 0.8)

        train_indices = indices[:split_point]
        test_indices = indices[split_point:]

        bank_splits[bank_name] = {
            "X_train": X[train_indices],
            "y_train": y[train_indices],
            "X_test": X[test_indices],
            "y_test": y[test_indices],
        }

        bank_data[bank_name] = len(train_indices)

    # All banks begin with the same global model.
    global_weights = np.zeros(FEATURE_COUNT, dtype=np.float64)

    round_logs = []

    print("\n====================================")
    print("STARTING FEDERATED LEARNING")
    print("====================================")

    for round_number in range(1, ROUNDS + 1):
        local_updates = []
        total_samples = 0

        print(f"\nFederated Round {round_number}/{ROUNDS}")

        for bank_name, split in bank_splits.items():
            local_weights = train_local_model(
                split["X_train"],
                split["y_train"],
                global_weights
            )

            sample_count = len(split["y_train"])
            local_updates.append((local_weights, sample_count))
            total_samples += sample_count

            print(
                f"{bank_name}: trained locally on "
                f"{sample_count:,} transactions"
            )

        # Weighted FedAvg: larger training sets contribute proportionally.
        aggregated_weights = np.zeros_like(global_weights)

        for local_weights, sample_count in local_updates:
            weight = sample_count / total_samples
            aggregated_weights += weight * local_weights

        global_weights = aggregated_weights

        # Evaluate the current global model on each bank's held-out data.
        round_recalls = []

        for bank_name, split in bank_splits.items():
            metrics = evaluate_model(
                split["X_test"],
                split["y_test"],
                global_weights
            )

            round_recalls.append(metrics["recall"])

            print(
                f"{bank_name} global model: "
                f"Recall={metrics['recall']:.4f}, "
                f"F1={metrics['f1']:.4f}, "
                f"PR-AUC={metrics['pr_auc']:.4f}"
            )

        round_logs.append({
            "round": round_number,
            "average_recall": float(np.mean(round_recalls)),
        })

    # Save the final global model.
    np.savez(
        "results/models/global_model.npz",
        weights=global_weights,
        numeric_features=np.array(NUMERIC_FEATURES),
        transaction_types=np.array(TRANSACTION_TYPES),
    )

    # Save final per-bank evaluation results.
    final_results = []

    print("\n====================================")
    print("FINAL GLOBAL MODEL RESULTS")
    print("====================================")

    for bank_name, split in bank_splits.items():
        metrics = evaluate_model(
            split["X_test"],
            split["y_test"],
            global_weights
        )

        metrics["bank"] = bank_name
        final_results.append(metrics)

        print(
            f"\n{bank_name}: "
            f"Precision={metrics['precision']:.4f}, "
            f"Recall={metrics['recall']:.4f}, "
            f"F1={metrics['f1']:.4f}, "
            f"PR-AUC={metrics['pr_auc']:.4f}"
        )

    pd.DataFrame(final_results).to_csv(
        "results/metrics/global_metrics.csv",
        index=False
    )

    pd.DataFrame(round_logs).to_csv(
        "results/metrics/federated_rounds.csv",
        index=False
    )

    print("\n====================================")
    print("FEDERATED LEARNING COMPLETED")
    print("====================================")
    print("Global model: results/models/global_model.npz")
    print("Metrics: results/metrics/global_metrics.csv")
    print("Rounds: results/metrics/federated_rounds.csv")
    print("\nNote: this is simulated FedAvg. Raw transaction rows")
    print("are processed locally by each bank in this program.")
    print("Individual model updates are not cryptographically")
    print("secure-aggregated in this version.")


if __name__ == "__main__":
    main()
