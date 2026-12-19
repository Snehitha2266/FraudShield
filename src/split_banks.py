
import pandas as pd
import numpy as np
from pathlib import Path

raw_file = Path("data/raw/PS_20174392719_1491204439457_log.csv")
output_dir = Path("data/banks")
output_dir.mkdir(parents=True, exist_ok=True)

print("Loading original dataset...")

df = pd.read_csv(raw_file)

print("Original transactions:", len(df))
print("Original fraud cases:", int(df["isFraud"].sum()))

df = df.sample(frac=1, random_state=42).reset_index(drop=True)

parts = np.array_split(np.arange(len(df)), 4)

banks = ["alpha", "beta", "gamma", "delta"]

for bank, indices in zip(banks, parts):
    part = df.iloc[indices].copy()

    output_file = output_dir / f"{bank}.csv"
    part.to_csv(output_file, index=False)

    print(f"\n{bank.upper()}")
    print("Transactions:", len(part))
    print("Fraud cases:", int(part["isFraud"].sum()))
    print("Saved:", output_file)

print("\nFOUR BALANCED DATASETS CREATED!")
