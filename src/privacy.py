
import os
import numpy as np
import pandas as pd

BANK_FILES = {
    "Alpha": "data/banks/alpha.csv",
    "Beta": "data/banks/beta.csv",
    "Gamma": "data/banks/gamma.csv",
    "Delta": "data/banks/delta.csv",
}

MAX_LEGITIMATE = 50000
CHUNK_SIZE = 100000
RANDOM_SEED = 42

NUMERIC_FEATURES = [
    "step",
    "amount",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest"
]

TRANSACTION_TYPES = [
    "CASH_IN",
    "CASH_OUT",
    "DEBIT",
    "PAYMENT",
    "TRANSFER"
]


def load_bank_sample(path):
    legitimate_sample = pd.DataFrame()
    fraud_parts = []

    columns = NUMERIC_FEATURES + ["type", "isFraud"]

    for chunk in pd.read_csv(
        path,
        usecols=columns,
        chunksize=CHUNK_SIZE
    ):
        fraud = chunk[chunk["isFraud"] == 1]
        legitimate = chunk[chunk["isFraud"] == 0]

        if not fraud.empty:
            fraud_parts.append(fraud)

        if not legitimate.empty:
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
        if fraud_parts
        else pd.DataFrame(columns=columns)
    )

    data = pd.concat(
        [legitimate_sample, fraud_sample],
        ignore_index=True
    )

    data = data.sample(
        frac=1,
        random_state=RANDOM_SEED
    ).reset_index(drop=True)

    return data


def make_features(data):
    numeric = data[NUMERIC_FEATURES].fillna(0).to_numpy(
        dtype=np.float64
    )

    numeric = np.maximum(numeric, 0)
    numeric = np.log1p(numeric)

    numeric[:, 0] /= 10.0
    numeric[:, 1:] /= 15.0

    categories = np.zeros(
        (len(data), len(TRANSACTION_TYPES))
    )

    values = data["type"].astype(str).to_numpy()

    for index, transaction_type in enumerate(TRANSACTION_TYPES):
        categories[:, index] = (
            values == transaction_type
        ).astype(float)

    intercept = np.ones((len(data), 1))

    X = np.concatenate(
        [numeric, categories, intercept],
        axis=1
    )

    y = data["isFraud"].to_numpy(dtype=np.float64)

    return X, y


def sigmoid(z):
    z = np.clip(z, -30, 30)
    return 1.0 / (1.0 + np.exp(-z))


def membership_attack_accuracy(
    member_scores,
    nonmember_scores,
    seed
):
    rng = np.random.default_rng(seed)

    member_order = rng.permutation(len(member_scores))
    nonmember_order = rng.permutation(len(nonmember_scores))

    member_scores = member_scores[member_order]
    nonmember_scores = nonmember_scores[nonmember_order]

    member_mid = len(member_scores) // 2
    nonmember_mid = len(nonmember_scores) // 2

    calibration = np.concatenate([
        member_scores[:member_mid],
        nonmember_scores[:nonmember_mid]
    ])

    calibration_labels = np.concatenate([
        np.ones(member_mid),
        np.zeros(nonmember_mid)
    ])

    evaluation_scores = np.concatenate([
        member_scores[member_mid:],
        nonmember_scores[nonmember_mid:]
    ])

    evaluation_labels = np.concatenate([
        np.ones(len(member_scores) - member_mid),
        np.zeros(len(nonmember_scores) - nonmember_mid)
    ])

    thresholds = np.linspace(0.5, 1.0, 501)

    best_threshold = 0.5
    best_accuracy = -1

    for threshold in thresholds:
        predictions = (
            calibration >= threshold
        ).astype(int)

        accuracy = np.mean(
            predictions == calibration_labels
        )

        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_threshold = threshold

    final_predictions = (
        evaluation_scores >= best_threshold
    ).astype(int)

    attack_accuracy = np.mean(
        final_predictions == evaluation_labels
    )

    return float(attack_accuracy), float(best_threshold)


def main():

    model_path = "results/models/global_model.npz"

    if not os.path.exists(model_path):
        raise FileNotFoundError(
            "Global model missing. Run src/server.py first."
        )

    model = np.load(model_path)
    global_weights = model["weights"]

    print("\n====================================")
    print("PRIVACY RISK EXPERIMENT")
    print("====================================")

    np.random.seed(RANDOM_SEED)

    member_features = []
    nonmember_features = []

    # Prepare membership test data for all four institutions.
    for bank_name, path in BANK_FILES.items():

        print(f"\nPreparing {bank_name} membership test...")

        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Missing dataset: {path}"
            )

        data = load_bank_sample(path)

        X, y = make_features(data)

        indices = np.random.permutation(len(y))

        split_point = int(len(y) * 0.8)

        train_indices = indices[:split_point]
        test_indices = indices[split_point:]

        member_features.append(X[train_indices])
        nonmember_features.append(X[test_indices])

    # Combine all institution samples.
    X_member = np.vstack(member_features)
    X_nonmember = np.vstack(nonmember_features)

    # Balance member and non-member groups.
    rng = np.random.default_rng(RANDOM_SEED)

    balanced_count = min(
        len(X_member),
        len(X_nonmember)
    )

    X_member = X_member[
        rng.choice(
            len(X_member),
            balanced_count,
            replace=False
        )
    ]

    X_nonmember = X_nonmember[
        rng.choice(
            len(X_nonmember),
            balanced_count,
            replace=False
        )
    ]

    print(
        "\nTraining-member samples:",
        len(X_member)
    )

    print(
        "Held-out non-member samples:",
        len(X_nonmember)
    )

    noise_levels = [0.0, 0.5, 1.0, 2.0]

    results = []

    weight_scale = max(
        float(np.std(global_weights)),
        1e-8
    )

    # Evaluate privacy risk at different noise levels.
    for sigma in noise_levels:

        rng = np.random.default_rng(RANDOM_SEED)

        noise = rng.normal(
            loc=0.0,
            scale=sigma * weight_scale,
            size=global_weights.shape
        )

        tested_weights = global_weights + noise

        member_probabilities = sigmoid(
            X_member @ tested_weights
        )

        nonmember_probabilities = sigmoid(
            X_nonmember @ tested_weights
        )

        # Calculate prediction confidence.
        member_confidence = np.maximum(
            member_probabilities,
            1.0 - member_probabilities
        )

        nonmember_confidence = np.maximum(
            nonmember_probabilities,
            1.0 - nonmember_probabilities
        )

        attack_accuracy, threshold = membership_attack_accuracy(
            member_confidence,
            nonmember_confidence,
            RANDOM_SEED
        )

        privacy_risk = max(
            0.0,
            (attack_accuracy - 0.5) * 200
        )

        results.append({
            "noise_sigma": sigma,
            "attack_accuracy": attack_accuracy,
            "privacy_risk_score": privacy_risk,
            "confidence_threshold": threshold
        })

        print(f"\nNoise sigma: {sigma:.1f}")

        print(
            f"Membership attack accuracy: {attack_accuracy:.4f}"
        )

        print(
            f"Experimental privacy risk: {privacy_risk:.2f}/100"
        )

    # Save privacy experiment results.
    os.makedirs(
        "results/privacy",
        exist_ok=True
    )

    output_path = (
        "results/privacy/privacy_risk_results.csv"
    )

    pd.DataFrame(results).to_csv(
        output_path,
        index=False
    )

    print("\n====================================")
    print("PRIVACY EXPERIMENT COMPLETED")
    print("====================================")

    print(f"Results saved to: {output_path}")

    print("\nInterpretation:")
    print("50% attack accuracy is approximately random guessing.")
    print("Higher attack accuracy means membership was easier to guess.")
    print("The risk score is an experimental indicator.")
    print("It is NOT a formal differential privacy guarantee.")
    print("Noise here perturbs model weights after training.")


if __name__ == "__main__":
    main()
