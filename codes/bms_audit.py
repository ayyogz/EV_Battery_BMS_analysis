import pandas as pd


def audit_dataframe(data):
    required_columns = ["battery", "cycle", "capacity", "SoH", "temperature", "voltage"]

    missing_columns = [
        column for column in required_columns if column not in data.columns
    ]

    if missing_columns:
        raise ValueError(f"Missing columns: {missing_columns}")

    scalar_columns = [
        column
        for column in data.columns
        if all(pd.api.types.is_scalar(value) for value in data[column])
    ]

    if scalar_columns:
        duplicate_rows = int(data[scalar_columns].duplicated().sum())
    else:
        duplicate_rows = 0

    capacity = pd.to_numeric(data["capacity"], errors="coerce")
    soh = pd.to_numeric(data["SoH"], errors="coerce")
    temperature = pd.to_numeric(data["temperature"], errors="coerce")

    report = {
        "rows": len(data),
        "missing_values": data[required_columns].isna().sum().to_dict(),
        "duplicate_rows": duplicate_rows,
        "invalid_capacity_rows": int((capacity <= 0).sum()),
        "invalid_soh_rows": int(((soh < 0) | (soh > 150)).sum()),
        "invalid_temperature_rows": int((temperature < -50).sum()),
    }

    return report


def audit_csv(path):
    data = pd.read_csv(path)
    return audit_dataframe(data)
