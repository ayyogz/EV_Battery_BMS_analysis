import pandas as pd


def audit_dataframe(data):
    required_columns = [
        "battery",
        "cycle",
        "capacity",
        "SoH",
        "temperature",
        "voltage"
    ]

    missing_columns = [
        column for column in required_columns
        if column not in data.columns
    ]

    if missing_columns:
        raise ValueError(f"Missing columns: {missing_columns}")

    report = {
        "rows": len(data),
        "missing_values": data[required_columns].isna().sum().to_dict(),
        "duplicate_rows": int(data.duplicated().sum()),
        "invalid_capacity_rows": int((data["capacity"] <= 0).sum()),
        "invalid_soh_rows": int(
            ((data["SoH"] < 0) | (data["SoH"] > 150)).sum()
        ),
        "invalid_temperature_rows": int(
            (data["temperature"] < -50).sum()
        )
    }

    return report


def audit_csv(path):
    data = pd.read_csv(path)
    return audit_dataframe(data)
