import pandas as pd
import numpy as np
from pathlib import Path

BANK_DIR = Path("data/banks")
MODEL_DIR = Path("results/models")
METRIC_DIR = Path("results/metrics")

MODEL_DIR.mkdir(parents=True, exist_ok=True)
METRIC_DIR.mkdir(parents=True, exist_ok=True)

NUMERIC = [
    "step", "amount", "oldbalanceOrg",
    "newbalanceOrig", "oldbalanceDest", "newbalanceDest"
]

def sigmoid(z):
    z = np.clip(z, -30, 30)
    return 1 / (1 + np.exp(-z))

def metrics(y, probabilities):
    predictions = (probabilities >= 0.5).astype(int)

    tp = np.sum((y == 1) & (predictions == 1))
    fp = np.sum((y == 0) & (predictions == 1))
    fn = np.sum((y == 1) & (predictions == 0))

    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-12)

    order = np.argsort(-probabilities)
    sorted_y = y[order]
    cumulative_tp = np.cumsum(sorted_y)
    cumulative_fp = np.cumsum(1 - sorted_y)

    precision_curve = cumulative_tp / np.maximum(
        cumulative_tp + cumulative_fp, 1
    )
    total_positive = max(np.sum(y), 1)
    pr_auc = np.sum(precision_curve * sorted_y) / total_positive

    return precision, recall, f1, pr_auc

def prepare_features(df, columns=None):
    numeric = df[NUMERIC].astype(float).copy()
    categorical = pd.get_dummies(df["type"], prefix="type", dtype=float)

    X = pd.concat([numeric, categorical], axis=1)

    if columns is not None:
        X = X.reindex(columns=columns, fill_value=0)

    return X

for bank in ["alpha", "beta", "gamma", "delta"]:
    print(f"\n========== {bank.upper()} ==========")

    df = pd.read_csv(BANK_DIR / f"{bank}.csv")

    fraud = df[df["isFraud"] == 1]
    normal = df[df["isFraud"] == 0].sample(
        n=min(100000, (df["isFraud"] == 0).sum()),
        random_state=42
    )

    data = pd.concat([normal, fraud]).sample(
        frac=1, random_state=42
    ).reset_index(drop=True)

    split = np.random.default_rng(42).permutation(len(data))
    cut = int(len(data) * 0.8)

    train = data.iloc[split[:cut]]
    test = data.iloc[split[cut:]]

    X_train_df = prepare_features(train)
    X_test_df = prepare_features(test, X_train_df.columns)

    columns = list(X_train_df.columns)

    X_train = X_train_df.to_numpy(dtype=float)
    X_test = X_test_df.to_numpy(dtype=float)

    y_train = train["isFraud"].to_numpy(dtype=float)
    y_test = test["isFraud"].to_numpy(dtype=float)

    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0)
    std[std < 1e-8] = 1

    X_train = (X_train - mean) / std
    X_test = (X_test - mean) / std

    X_train = np.column_stack([np.ones(len(X_train)), X_train])
    X_test = np.column_stack([np.ones(len(X_test)), X_test])

    weights = np.zeros(X_train.shape[1])
    n_positive = max(np.sum(y_train), 1)
    n_negative = max(len(y_train) - n_positive, 1)

    sample_weights = np.where(
        y_train == 1,
        len(y_train) / (2 * n_positive),
        len(y_train) / (2 * n_negative)
    )

    rng = np.random.default_rng(42)
    learning_rate = 0.01
    batch_size = 4096

    for epoch in range(25):
        indices = rng.permutation(len(X_train))

        for start in range(0, len(indices), batch_size):
            batch = indices[start:start + batch_size]

            xb = X_train[batch]
            yb = y_train[batch]
            sw = sample_weights[batch]

            predictions = sigmoid(xb @ weights)
            gradient = xb.T @ ((predictions - yb) * sw) / len(batch)

            weights -= learning_rate * gradient

        if (epoch + 1) % 5 == 0:
            print(f"Epoch {epoch + 1}/25 completed")

    probabilities = sigmoid(X_test @ weights)

    precision, recall, f1, pr_auc = metrics(
        y_test, probabilities
    )

    model_file = MODEL_DIR / f"{bank}_model.npz"

    np.savez(
        model_file,
        weights=weights,
        mean=mean,
        std=std,
        columns=np.array(columns)
    )

    result = {
        "bank": bank,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "pr_auc": pr_auc
    }

    pd.DataFrame([result]).to_csv(
        METRIC_DIR / f"{bank}_metrics.csv",
        index=False
    )

    print("Train transactions:", len(train))
    print("Test transactions:", len(test))
    print("Test fraud cases:", int(y_test.sum()))
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1:        {f1:.4f}")
    print(f"PR-AUC:    {pr_auc:.4f}")

print("\nALL FOUR NUMPY LOGISTIC REGRESSION MODELS TRAINED!")
