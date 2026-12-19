import hashlib
import hmac
import pandas as pd
import os

# In a real deployment, this secret must be securely managed
# and shared only through an agreed secure process.
SHARED_SECRET = b"FraudShield_Demo_Secret_2026"

TIME_WINDOW_HOURS = 6
MIN_BANKS = 2


def pseudonymize(account_id):
    """Convert an account ID into a keyed pseudonymous identifier."""
    return hmac.new(
        SHARED_SECRET,
        str(account_id).encode("utf-8"),
        hashlib.sha256
    ).hexdigest()


def detect_cross_bank_patterns(events):
    data = pd.DataFrame(events)

    # Replace original account IDs with HMAC identifiers.
    data["account_hash"] = data["account_id"].apply(pseudonymize)

    alerts = []

    for account_hash, group in data.groupby("account_hash"):
        group = group.sort_values("hour").reset_index(drop=True)

        # Look for activity across different banks within the time window.
        for start in range(len(group)):
            window = group[
                (group["hour"] >= group.loc[start, "hour"]) &
                (group["hour"] <= group.loc[start, "hour"] + TIME_WINDOW_HOURS)
            ]

            banks = sorted(window["bank"].unique())

            if len(banks) >= MIN_BANKS:
                alerts.append({
                    "account_hash": account_hash[:16],
                    "banks_involved": ", ".join(banks),
                    "bank_count": len(banks),
                    "transactions": len(window),
                    "time_window_hours": TIME_WINDOW_HOURS,
                    "risk_level": "HIGH"
                })
                break

    if not alerts:
        return pd.DataFrame(columns=[
            "account_hash", "banks_involved", "bank_count",
            "transactions", "time_window_hours", "risk_level"
        ])

    return pd.DataFrame(alerts).drop_duplicates(
        subset=["account_hash"]
    ).sort_values("bank_count", ascending=False)


def main():
    os.makedirs("results/metrics", exist_ok=True)

    # Planted demonstration events.
    # The same synthetic mule account appears across multiple banks.
    events = [
        {"bank": "Alpha", "account_id": "MULE_001", "hour": 100},
        {"bank": "Beta",  "account_id": "MULE_001", "hour": 102},
        {"bank": "Gamma", "account_id": "MULE_001", "hour": 104},

        {"bank": "Alpha", "account_id": "MULE_002", "hour": 200},
        {"bank": "Gamma", "account_id": "MULE_002", "hour": 203},

        {"bank": "Alpha", "account_id": "NORMAL_001", "hour": 300},
        {"bank": "Beta",  "account_id": "NORMAL_002", "hour": 301},
        {"bank": "Gamma", "account_id": "NORMAL_003", "hour": 302},
    ]

    print("\n====================================")
    print("CROSS-BANK FRAUD INTELLIGENCE")
    print("====================================")

    alerts = detect_cross_bank_patterns(events)

    if alerts.empty:
        print("No cross-bank patterns detected.")
    else:
        print("\nSuspicious cross-bank patterns:")
        print(alerts.to_string(index=False))

    output_path = "results/metrics/cross_bank_alerts.csv"
    alerts.to_csv(output_path, index=False)

    print("\n====================================")
    print("CROSS-BANK DETECTION COMPLETED")
    print("====================================")
    print(f"Alerts saved to: {output_path}")
    print("Original account IDs are not included in the output.")
    print("Note: these are planted synthetic demonstration events.")
    print("HMAC pseudonymisation is not full cryptographic PSI.")


if __name__ == "__main__":
    main()
