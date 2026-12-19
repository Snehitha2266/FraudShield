import pandas as pd
import numpy as np
from pathlib import Path

RAW_FILE = Path("data/raw/PS_20174392719_1491204439457_log.csv")
OUTPUT_DIR = Path("data/banks")
RANDOM_STATE = 42

print("Loading PaySim dataset...")
df = pd.read_csv(RAW_FILE)

# Keep 500 unique rows aside for the Delta cold-start institution.
delta = df.sample(n=500, random_state=RANDOM_STATE)
remaining = df.drop(index=delta.index).copy()

# Separate fraudulent and legitimate transactions.
fraud = remaining[remaining["isFraud"] == 1].copy()
normal = remaining[remaining["isFraud"] == 0].copy()

rng = np.random.default_rng(RANDOM_STATE)

# Split legitimate transactions proportionally.
normal["bank"] = rng.choice(
    ["Alpha", "Beta", "Gamma"],
    size=len(normal),
    p=[0.50, 0.30, 0.20]
)

# Give Alpha more TRANSFER fraud and Beta more CASH_OUT fraud.
fraud["bank"] = ""

transfer_mask = fraud["type"] == "TRANSFER"
cashout_mask = fraud["type"] == "CASH_OUT"

fraud.loc[transfer_mask, "bank"] = rng.choice(
    ["Alpha", "Beta", "Gamma"],
    size=transfer_mask.sum(),
    p=[0.70, 0.20, 0.10]
)

fraud.loc[cashout_mask, "bank"] = rng.choice(
    ["Alpha", "Beta", "Gamma"],
    size=cashout_mask.sum(),
    p=[0.20, 0.70, 0.10]
)

# Combine the three main institutions.
combined = pd.concat([normal, fraud], ignore_index=True)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

for bank in ["Alpha", "Beta", "Gamma"]:
    bank_df = combined[combined["bank"] == bank].drop(columns=["bank"])
    bank_df = bank_df.sample(frac=1, random_state=RANDOM_STATE)

    output_file = OUTPUT_DIR / f"{bank.lower()}.csv"
    bank_df.to_csv(output_file, index=False)

    print(f"\n{bank}: {len(bank_df):,} transactions")
    print("Fraud cases:", int(bank_df["isFraud"].sum()))
    print("Fraud by transaction type:")
    print(bank_df[bank_df["isFraud"] == 1]["type"].value_counts())

# Save Delta separately.
delta = delta.sample(frac=1, random_state=RANDOM_STATE)
delta.to_csv(OUTPUT_DIR / "delta.csv", index=False)

print(f"\nDelta: {len(delta):,} transactions")
print("Delta fraud cases:", int(delta["isFraud"].sum()))

print("\nAll four simulated bank datasets created successfully!")
