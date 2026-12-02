import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import scipy.io
import h5py

from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from patsy import bs
import statsmodels.formula.api as smf

warnings.filterwarnings("ignore")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "dataset", "Battery_DataSet")
OUT = os.path.join(ROOT, "outputs")
GRAPHS = os.path.join(OUT, "graphs")
REPORTS = os.path.join(OUT, "reports")
RESULTS = os.path.join(OUT, "results")

for folder in [GRAPHS, REPORTS, RESULTS]:
    os.makedirs(folder, exist_ok=True)

BATTERIES = ["B0005", "B0006", "B0007", "B0018"]
NOMINAL_CAPACITY = 2.0
IMBALANCE_LIMIT = 0.15
RUL_THRESHOLD = 80.0


def get_array(structure, field):
    try:
        value = structure[field]
        return np.asarray(value, dtype=float).squeeze().reshape(-1)
    except (KeyError, TypeError, ValueError, IndexError):
        return np.array([], dtype=float)


def get_text(value):
    value = np.asarray(value).squeeze()
    while isinstance(value, np.ndarray) and value.size == 1:
        value = value.item()
    if isinstance(value, bytes):
        return value.decode(errors="ignore")
    return str(value)


def get_number(structure, field, default=np.nan):
    try:
        values = np.asarray(structure[field], dtype=float).reshape(-1)
        values = values[np.isfinite(values)]
        return float(values[0]) if len(values) else default
    except (KeyError, TypeError, ValueError, IndexError):
        return default


def extract_battery(battery_name):
    path = os.path.join(DATA, battery_name + ".mat")

    if not os.path.isfile(path):
        print("Dataset file missing:", path)
        return []

    mat = scipy.io.loadmat(path)
    if battery_name not in mat:
        print("MATLAB variable missing:", battery_name)
        return []

    battery = mat[battery_name][0, 0]
    operations = np.asarray(battery["cycle"]).squeeze()
    records = []
    discharge_number = 0
    impedance_number = 0

    for operation_number, operation in enumerate(np.atleast_1d(operations), start=1):
        kind = get_text(operation["type"]).lower()
        data = np.asarray(operation["data"]).squeeze()
        ambient = get_number(operation, "ambient_temperature")

        voltage = get_array(data, "Voltage_measured")
        current = get_array(data, "Current_measured")
        temperature = get_array(data, "Temperature_measured")
        time_values = get_array(data, "Time")

        capacity = get_number(data, "Capacity")
        resistance = get_number(data, "Re")
        charge_transfer_resistance = get_number(data, "Rct")

        if kind == "discharge":
            discharge_number += 1
            if not np.isfinite(capacity):
                capacity = np.nan
        elif kind == "impedance":
            impedance_number += 1

        mean_current = float(np.nanmean(current)) if current.size else np.nan
        mean_voltage = float(np.nanmean(voltage)) if voltage.size else np.nan
        mean_temperature = float(np.nanmean(temperature)) if temperature.size else np.nan

        estimated_dod = np.nan
        if kind == "discharge" and len(current) > 1 and len(time_values) == len(current):
            valid = np.isfinite(current) & np.isfinite(time_values)
            if valid.sum() > 1:
                order = np.argsort(time_values[valid])
                t = time_values[valid][order]
                i = np.abs(current[valid][order])
                elapsed_seconds = np.maximum(0, t[-1] - t[0])
                discharged_ah = np.trapezoid(i, t) / 3600.0
                if elapsed_seconds > 0:
                    estimated_dod = min(100.0, discharged_ah / NOMINAL_CAPACITY * 100.0)

        records.append({
            "battery": battery_name,
            "operation": operation_number,
            "cycle": discharge_number if kind == "discharge" else np.nan,
            "impedance_cycle": impedance_number if kind == "impedance" else np.nan,
            "type": kind,
            "capacity": capacity if kind == "discharge" else np.nan,
            "voltage": mean_voltage,
            "current": mean_current,
            "temperature": mean_temperature,
            "ambient_temperature": ambient,
            "resistance": resistance,
            "Rct": charge_transfer_resistance,
            "estimated_DoD": estimated_dod,
            "voltage_curve": voltage,
            "current_curve": current,
            "temperature_curve": temperature,
            "time_curve": time_values
        })

    return records


class CellImbalanceFaultError(Exception):
    pass


class ChargeCycle:
    def __init__(self, voltage, current, temperature, time_values):
        self.voltage = np.asarray(voltage, dtype=float)
        self.current = np.asarray(current, dtype=float)
        self.temperature = np.asarray(temperature, dtype=float)
        self.time = np.asarray(time_values, dtype=float)


class Cell:
    def __init__(self, cell_id, capacity):
        self.cell_id = cell_id
        self.capacity = float(capacity)
        self.voltage = np.nan

    def update_voltage(self, voltage):
        self.voltage = float(voltage)


class Module:
    def __init__(self, module_id, cells):
        self.module_id = module_id
        self.cells = list(cells)

    def check_imbalance(self, limit=IMBALANCE_LIMIT):
        values = np.array([cell.voltage for cell in self.cells], dtype=float)
        values = values[np.isfinite(values)]
        if len(values) > 1 and np.ptp(values) > limit:
            raise CellImbalanceFaultError(
                f"Voltage difference in module {self.module_id} exceeds {limit:.2f} V"
            )
        return True


class Pack:
    def __init__(self, modules):
        self.modules = list(modules)

    def check_pack(self):
        for module in self.modules:
            module.check_imbalance()
        return True


def rolling_mean_strided(values, window=5):
    values = np.ascontiguousarray(values, dtype=float)
    if len(values) < window:
        return np.array([], dtype=float)
    shape = (len(values) - window + 1, window)
    strides = (values.strides[0], values.strides[0])
    windows = np.lib.stride_tricks.as_strided(
        values, shape=shape, strides=strides, writeable=False
    )
    return np.nanmean(windows, axis=1)


def fit_equivalent_circuit(current, voltage):
    current = np.asarray(current, dtype=np.float64)
    voltage = np.asarray(voltage, dtype=np.float64)
    valid = np.isfinite(current) & np.isfinite(voltage)
    x = current[valid]
    y = voltage[valid]

    if len(x) < 3 or np.var(x) == 0:
        return np.nan, np.nan

    try:
        from numba import njit

        @njit
        def calculate_parameters(x_values, y_values):
            n = len(x_values)
            sum_x = 0.0
            sum_y = 0.0
            sum_xx = 0.0
            sum_xy = 0.0

            for index in range(n):
                sum_x += x_values[index]
                sum_y += y_values[index]
                sum_xx += x_values[index] * x_values[index]
                sum_xy += x_values[index] * y_values[index]

            denominator = n * sum_xx - sum_x * sum_x
            if abs(denominator) < 1e-12:
                return np.nan, np.nan

            slope = (n * sum_xy - sum_x * sum_y) / denominator
            intercept = (sum_y - slope * sum_x) / n
            return -slope, intercept

        return calculate_parameters(x, y)
    except Exception:
        slope, intercept = np.polyfit(x, y, 1)
        return -float(slope), float(intercept)


def save_plot(path):
    plt.tight_layout()
    plt.savefig(path, dpi=180, bbox_inches="tight")
    plt.close()


def clean_numeric_frame(frame):
    result = frame.copy()
    for column in result.columns:
        if pd.api.types.is_numeric_dtype(result[column]):
            result[column] = result[column].replace([np.inf, -np.inf], np.nan)
    return result


print("Loading NASA battery dataset")

all_records = []
for battery_name in BATTERIES:
    print("Reading", battery_name)
    all_records.extend(extract_battery(battery_name))

df = pd.DataFrame(all_records)

if df.empty:
    raise SystemExit(
        "No data loaded. Check that B0005.mat, B0006.mat, B0007.mat and B0018.mat "
        "are inside dataset/Battery_DataSet."
    )

df = clean_numeric_frame(df)
df.to_csv(os.path.join(RESULTS, "battery_operations.csv"), index=False)

discharge = df[df["type"] == "discharge"].copy()
discharge = discharge.dropna(subset=["capacity"])
discharge = discharge.sort_values(["battery", "cycle"]).reset_index(drop=True)

if discharge.empty:
    raise SystemExit("No discharge capacity records were found in the MATLAB files.")

discharge["initial_capacity"] = discharge.groupby("battery")["capacity"].transform("first")
discharge["SoH"] = discharge["capacity"] / discharge["initial_capacity"] * 100.0
discharge["capacity_fade"] = 100.0 - discharge["SoH"]
discharge["estimated_C_rate"] = discharge["current"].abs() / NOMINAL_CAPACITY
discharge["estimated_DoD"] = discharge["estimated_DoD"].clip(0, 100)

discharge.to_csv(os.path.join(RESULTS, "capacity_fade.csv"), index=False)

print("\nUNIT I: Object-oriented battery management")

cells = [Cell("C1", NOMINAL_CAPACITY), Cell("C2", NOMINAL_CAPACITY), Cell("C3", NOMINAL_CAPACITY)]
for cell, voltage in zip(cells, [4.10, 4.08, 4.09]):
    cell.update_voltage(voltage)

module = Module("M1", cells)
pack = Pack([module])

try:
    pack.check_pack()
    print("Demonstration pack status: NORMAL")
except CellImbalanceFaultError as error:
    print("Demonstration pack fault:", error)

cycle_example = discharge.iloc[0]
charge_cycle = ChargeCycle(
    cycle_example["voltage_curve"],
    cycle_example["current_curve"],
    cycle_example["temperature_curve"],
    cycle_example["time_curve"]
)

print("ChargeCycle object created with", len(charge_cycle.voltage), "voltage samples")
print("Extracted discharge records:", len(discharge))

print("\nUNIT II: Statistical modelling and machine-learning validation")

model_data = discharge.dropna(
    subset=["SoH", "capacity_fade", "temperature", "estimated_C_rate", "estimated_DoD"]
).copy()

model_data["ambient_temperature"] = model_data["ambient_temperature"].fillna(
    model_data["temperature"]
)

if len(model_data) >= 12:
    try:
        statistical_model = smf.ols(
            "capacity_fade ~ estimated_C_rate + estimated_DoD + "
            "bs(ambient_temperature, df=3) + "
            "estimated_C_rate:estimated_DoD",
            data=model_data
        ).fit()

        with open(os.path.join(REPORTS, "statistical_model.txt"), "w") as file:
            file.write(statistical_model.summary().as_text())

        print(statistical_model.summary())
    except Exception as error:
        print("Statsmodels model could not be fitted:", error)

features = [
    "temperature",
    "ambient_temperature",
    "estimated_C_rate",
    "estimated_DoD",
    "resistance",
    "Rct"
]

ml_data = model_data.dropna(subset=["SoH"]).copy()
ml_data[features] = ml_data[features].replace([np.inf, -np.inf], np.nan)

if ml_data["battery"].nunique() >= 2 and len(ml_data) >= 12:
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=42)
    train_index, test_index = next(
        splitter.split(ml_data[features], ml_data["SoH"], groups=ml_data["battery"])
    )

    X_train = ml_data.iloc[train_index][features]
    X_test = ml_data.iloc[test_index][features]
    y_train = ml_data.iloc[train_index]["SoH"]
    y_test = ml_data.iloc[test_index]["SoH"]

    soh_model = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LinearRegression()
    )

    soh_model.fit(X_train, y_train)
    predictions = soh_model.predict(X_test)

    print("Test batteries:", sorted(ml_data.iloc[test_index]["battery"].unique()))
    print("SoH test MAE:", mean_absolute_error(y_test, predictions))
    print("SoH test MSE:", mean_squared_error(y_test, predictions))

    if len(y_test) > 1 and y_test.nunique() > 1:
        print("SoH test R2:", r2_score(y_test, predictions))

    prediction_table = ml_data.iloc[test_index][
        ["battery", "cycle", "SoH"]
    ].copy()
    prediction_table["predicted_SoH"] = predictions
    prediction_table.to_csv(
        os.path.join(RESULTS, "soh_test_predictions.csv"), index=False
    )

    with open(os.path.join(REPORTS, "soh_model_metrics.txt"), "w") as file:
        file.write(f"Test batteries: {sorted(ml_data.iloc[test_index]['battery'].unique())}\n")
        file.write(f"MAE: {mean_absolute_error(y_test, predictions):.6f}\n")
        file.write(f"MSE: {mean_squared_error(y_test, predictions):.6f}\n")
        if len(y_test) > 1 and y_test.nunique() > 1:
            file.write(f"R2: {r2_score(y_test, predictions):.6f}\n")
else:
    print("Not enough records or battery groups for grouped SoH validation.")

print("\nUNIT III: Numerical computing and electro-thermal calculations")

battery_mean_voltage = (
    discharge.groupby("battery")["voltage"].mean().dropna()
)

if len(battery_mean_voltage) > 1:
    voltage_values = battery_mean_voltage.to_numpy(dtype=float)
    voltage_divergence = np.subtract.outer(voltage_values, voltage_values)
    voltage_labels = battery_mean_voltage.index.tolist()

    pd.DataFrame(
        voltage_divergence,
        index=voltage_labels,
        columns=voltage_labels
    ).to_csv(os.path.join(RESULTS, "battery_voltage_difference.csv"))

    plt.figure(figsize=(7, 5))
    sns.heatmap(
        voltage_divergence,
        annot=True,
        fmt=".4f",
        cmap="coolwarm",
        center=0,
        xticklabels=voltage_labels,
        yticklabels=voltage_labels
    )
    plt.title("Mean Voltage Difference Between Separate NASA Battery Experiments")
    plt.xlabel("Battery")
    plt.ylabel("Battery")
    save_plot(os.path.join(GRAPHS, "battery_voltage_difference.png"))
else:
    print("Voltage difference matrix skipped: fewer than two batteries have voltage data.")

rolling_rows = []

for battery_name, battery_data in discharge.groupby("battery"):
    resistance_values = battery_data["resistance"].dropna().to_numpy(dtype=float)
    rolling_values = rolling_mean_strided(resistance_values, 5)

    for index, value in enumerate(rolling_values, start=1):
        rolling_rows.append({
            "battery": battery_name,
            "rolling_window": index,
            "rolling_resistance": value
        })

rolling_frame = pd.DataFrame(rolling_rows)
rolling_frame.to_csv(os.path.join(RESULTS, "rolling_resistance.csv"), index=False)

try:
    from numba import vectorize, float64

    @vectorize([float64(float64, float64)])
    def heat_generation(current_value, resistance_value):
        return current_value * current_value * resistance_value

    numba_available = True
except Exception:
    numba_available = False

heat_resistance = discharge["resistance"].copy()
valid_resistance = heat_resistance[
    np.isfinite(heat_resistance) & (heat_resistance > 0)
]

if len(valid_resistance):
    fallback_resistance = float(valid_resistance.median())
else:
    fallback_resistance = np.nan

current_values = discharge["current"].abs().to_numpy(dtype=float)
resistance_values = heat_resistance.to_numpy(dtype=float)
resistance_values[
    ~np.isfinite(resistance_values) | (resistance_values <= 0)
] = fallback_resistance

if numba_available and np.isfinite(resistance_values).any():
    heat_values = heat_generation(
        np.nan_to_num(current_values, nan=0.0),
        np.nan_to_num(resistance_values, nan=0.0)
    )
else:
    heat_values = current_values ** 2 * resistance_values

discharge["heat_generation_estimate_W"] = heat_values
discharge.to_csv(os.path.join(RESULTS, "capacity_fade.csv"), index=False)

print("Heat generation estimates calculated using I²R where resistance is available.")

print("\nUNIT IV: HDF5 storage, equivalent-circuit fitting and plots")

hdf5_path = os.path.join(RESULTS, "battery_curves.h5")

with h5py.File(hdf5_path, "w") as h5:
    for record in all_records:
        if record["type"] not in ["charge", "discharge"]:
            continue

        battery_group = h5.require_group(record["battery"])
        cycle_number = record["cycle"]

        if not np.isfinite(cycle_number):
            continue

        group_name = f"{record['type']}_{int(cycle_number):04d}"
        if group_name in battery_group:
            del battery_group[group_name]

        cycle_group = battery_group.create_group(group_name)
        cycle_group.create_dataset("voltage", data=record["voltage_curve"])
        cycle_group.create_dataset("current", data=record["current_curve"])
        cycle_group.create_dataset("temperature", data=record["temperature_curve"])
        cycle_group.create_dataset("time", data=record["time_curve"])

print("HDF5 cycle curves saved:", hdf5_path)

fit_rows = []

for battery_name, battery_data in discharge.groupby("battery"):
    resistance_fit, open_voltage = fit_equivalent_circuit(
        battery_data["current"].to_numpy(dtype=float),
        battery_data["voltage"].to_numpy(dtype=float)
    )
    fit_rows.append({
        "battery": battery_name,
        "estimated_series_resistance": resistance_fit,
        "estimated_open_circuit_voltage": open_voltage
    })

fit_frame = pd.DataFrame(fit_rows)
fit_frame.to_csv(os.path.join(RESULTS, "equivalent_circuit_parameters.csv"), index=False)
print(fit_frame)

sns.set_theme(style="whitegrid")

plt.figure(figsize=(10, 5))
for battery_name, battery_data in discharge.groupby("battery"):
    plt.plot(
        battery_data["cycle"],
        battery_data["SoH"],
        label=battery_name
    )
plt.axhline(RUL_THRESHOLD, linestyle="--", label="80% SoH threshold")
plt.xlabel("Discharge cycle")
plt.ylabel("State of Health (%)")
plt.title("Battery State of Health Trajectory")
plt.legend()
save_plot(os.path.join(GRAPHS, "soh_trajectory.png"))

plt.figure(figsize=(10, 5))
for battery_name, battery_data in discharge.groupby("battery"):
    plt.plot(
        battery_data["cycle"],
        battery_data["capacity"],
        label=battery_name
    )
plt.xlabel("Discharge cycle")
plt.ylabel("Measured capacity (Ah)")
plt.title("Battery Capacity Degradation")
plt.legend()
save_plot(os.path.join(GRAPHS, "capacity_fade.png"))

temperature_data = df[df["type"] == "discharge"].pivot_table(
    index="battery",
    columns="cycle",
    values="temperature",
    aggfunc="mean"
)

plt.figure(figsize=(13, 5))
sns.heatmap(temperature_data, cmap="coolwarm")
plt.xlabel("Discharge cycle")
plt.ylabel("Battery experiment")
plt.title("Measured Discharge Temperature Heatmap")
save_plot(os.path.join(GRAPHS, "temperature_heatmap.png"))

plt.figure(figsize=(10, 5))
for battery_name, battery_data in discharge.groupby("battery"):
    impedance = battery_data.dropna(subset=["resistance"])
    if not impedance.empty:
        plt.plot(
            impedance["cycle"],
            impedance["resistance"],
            label=battery_name
        )
plt.xlabel("Discharge cycle")
plt.ylabel("Measured Re (ohm)")
plt.title("Measured Internal Resistance Trend")
plt.legend()
save_plot(os.path.join(GRAPHS, "internal_resistance.png"))

plt.figure(figsize=(10, 5))
for battery_name, battery_data in df[df["type"] == "impedance"].groupby("battery"):
    impedance_data = battery_data.dropna(subset=["Rct"])
    if not impedance_data.empty:
        plt.plot(
            impedance_data["impedance_cycle"],
            impedance_data["Rct"],
            label=battery_name
        )
plt.xlabel("Impedance measurement number")
plt.ylabel("Measured Rct (ohm)")
plt.title("Charge Transfer Resistance Trend")
plt.legend()
save_plot(os.path.join(GRAPHS, "charge_transfer_resistance.png"))

if rolling_frame.empty:
    print("Rolling resistance graph skipped: insufficient resistance samples.")
else:
    plt.figure(figsize=(10, 5))
    for battery_name, battery_data in rolling_frame.groupby("battery"):
        plt.plot(
            battery_data["rolling_window"],
            battery_data["rolling_resistance"],
            label=battery_name
        )
    plt.xlabel("Rolling window")
    plt.ylabel("Mean resistance (ohm)")
    plt.title("Rolling Internal Resistance")
    plt.legend()
    save_plot(os.path.join(GRAPHS, "rolling_resistance.png"))

plt.figure(figsize=(10, 5))
for battery_name, battery_data in discharge.groupby("battery"):
    plt.plot(
        battery_data["cycle"],
        battery_data["heat_generation_estimate_W"],
        label=battery_name
    )
plt.xlabel("Discharge cycle")
plt.ylabel("Estimated heat generation (W)")
plt.title("Estimated Electro-Thermal Heat Generation")
plt.legend()
save_plot(os.path.join(GRAPHS, "heat_generation.png"))

print("Nyquist plot not generated because these MAT files do not provide frequency-resolved complex impedance.")

print("\nUNIT V: Fleet telemetry, Parquet, PySpark and RUL models")

telemetry_columns = [
    "battery", "cycle", "capacity", "SoH", "capacity_fade",
    "voltage", "current", "temperature", "ambient_temperature",
    "resistance", "Rct", "estimated_C_rate", "estimated_DoD",
    "heat_generation_estimate_W"
]

telemetry = discharge[telemetry_columns].copy()
telemetry.to_csv(os.path.join(RESULTS, "fleet_telemetry.csv"), index=False)

try:
    telemetry.to_parquet(
        os.path.join(RESULTS, "fleet_telemetry.parquet"),
        index=False
    )
    print("Fleet Parquet table saved.")
except Exception as error:
    print("Parquet export skipped:", error)

try:
    from pyspark.sql import SparkSession
    from pyspark.sql.functions import avg, min as spark_min, max as spark_max, count

    spark = (
        SparkSession.builder
        .appName("EVBatteryBMS")
        .master("local[*]")
        .getOrCreate()
    )

    spark_frame = spark.createDataFrame(telemetry)
    fleet_summary = spark_frame.groupBy("battery").agg(
        count("*").alias("discharge_records"),
        avg("SoH").alias("average_SoH"),
        spark_min("SoH").alias("minimum_SoH"),
        spark_max("capacity").alias("maximum_capacity"),
        avg("temperature").alias("average_temperature")
    )

    fleet_summary.write.mode("overwrite").parquet(
        os.path.join(RESULTS, "pyspark_fleet_summary")
    )
    fleet_summary.show()
    spark.stop()
except Exception as error:
    print("PySpark aggregation skipped:", error)

rul_data = discharge.sort_values(["battery", "cycle"]).copy()
rul_data["RUL"] = np.nan
crossing_batteries = []

for battery_name, battery_data in rul_data.groupby("battery"):
    battery_data = battery_data.sort_values("cycle")
    crossed = battery_data[battery_data["SoH"] <= RUL_THRESHOLD]

    if crossed.empty:
        continue

    crossing_cycle = int(crossed.iloc[0]["cycle"])
    crossing_batteries.append(battery_name)
    mask = rul_data["battery"] == battery_name
    rul_data.loc[mask, "RUL"] = (
        crossing_cycle - rul_data.loc[mask, "cycle"]
    ).clip(lower=0)

sequence_length = 10
sequence_records = []

for battery_name, battery_data in rul_data.groupby("battery"):
    battery_data = battery_data.sort_values("cycle").reset_index(drop=True)
    battery_data = battery_data.dropna(subset=["RUL", "SoH"])

    if battery_name not in crossing_batteries:
        continue

    soh_values = battery_data["SoH"].to_numpy(dtype=float)
    rul_values = battery_data["RUL"].to_numpy(dtype=float)

    for end_index in range(sequence_length - 1, len(battery_data)):
        start_index = end_index - sequence_length + 1
        sequence = soh_values[start_index:end_index + 1]
        target = rul_values[end_index]

        if len(sequence) == sequence_length and np.isfinite(sequence).all():
            sequence_records.append({
                "battery": battery_name,
                "sequence": sequence,
                "RUL": target
            })

if len(sequence_records) >= 10 and len(crossing_batteries) >= 2:
    sequence_batteries = sorted(set(item["battery"] for item in sequence_records))
    train_batteries = sequence_batteries[:-1]
    test_battery = sequence_batteries[-1]

    train_sequences = [
        item for item in sequence_records if item["battery"] in train_batteries
    ]
    test_sequences = [
        item for item in sequence_records if item["battery"] == test_battery
    ]

    X_train = np.array([item["sequence"] for item in train_sequences], dtype=np.float32)
    y_train = np.array([item["RUL"] for item in train_sequences], dtype=np.float32)
    X_test = np.array([item["sequence"] for item in test_sequences], dtype=np.float32)
    y_test = np.array([item["RUL"] for item in test_sequences], dtype=np.float32)

    X_train = X_train[:, :, np.newaxis]
    X_test = X_test[:, :, np.newaxis]

    try:
        import torch
        import torch.nn as nn
        from torch.utils.data import DataLoader, TensorDataset

        class BatteryGRU(nn.Module):
            def __init__(self):
                super().__init__()
                self.gru = nn.GRU(
                    input_size=1,
                    hidden_size=24,
                    batch_first=True
                )
                self.output = nn.Linear(24, 1)

            def forward(self, values):
                result, _ = self.gru(values)
                return self.output(result[:, -1, :]).squeeze(1)

        torch.manual_seed(42)
        torch_model = BatteryGRU()
        optimizer = torch.optim.Adam(torch_model.parameters(), lr=0.01)
        loss_function = nn.MSELoss()

        train_dataset = TensorDataset(
            torch.tensor(X_train),
            torch.tensor(y_train)
        )
        train_loader = DataLoader(
            train_dataset,
            batch_size=32,
            shuffle=True
        )

        for epoch in range(40):
            torch_model.train()
            for batch_x, batch_y in train_loader:
                optimizer.zero_grad()
                loss = loss_function(torch_model(batch_x), batch_y)
                loss.backward()
                optimizer.step()

        torch_model.eval()
        with torch.no_grad():
            torch_predictions = torch_model(
                torch.tensor(X_test)
            ).numpy()

        torch_mae = mean_absolute_error(y_test, torch_predictions)
        with open(os.path.join(REPORTS, "pytorch_gru_metrics.txt"), "w") as file:
            file.write(f"Test battery: {test_battery}\nMAE: {torch_mae:.6f}\n")

        print("PyTorch GRU RUL test MAE:", torch_mae)
        torch.save(torch_model.state_dict(), os.path.join(RESULTS, "battery_gru.pth"))
    except Exception as error:
        print("PyTorch GRU training skipped:", error)

    try:
        import tensorflow as tf
        from tensorflow.keras import Sequential
        from tensorflow.keras.layers import GRU, Dense, Input

        tf.random.set_seed(42)

        keras_model = Sequential([
            Input(shape=(sequence_length, 1)),
            GRU(24),
            Dense(1)
        ])

        keras_model.compile(optimizer="adam", loss="mse", metrics=["mae"])
        keras_model.fit(
            X_train,
            y_train,
            epochs=40,
            batch_size=32,
            verbose=0
        )

        keras_predictions = keras_model.predict(X_test, verbose=0).reshape(-1)
        keras_mae = mean_absolute_error(y_test, keras_predictions)

        keras_model.save(os.path.join(RESULTS, "battery_keras_gru.keras"))

        with open(os.path.join(REPORTS, "keras_gru_metrics.txt"), "w") as file:
            file.write(f"Test battery: {test_battery}\nMAE: {keras_mae:.6f}\n")

        print("Keras GRU RUL test MAE:", keras_mae)
    except Exception as error:
        print("Keras GRU training skipped:", error)

    rul_predictions = pd.DataFrame({
        "actual_RUL": y_test,
        "test_battery": test_battery
    })
    rul_predictions.to_csv(
        os.path.join(RESULTS, "rul_test_targets.csv"),
        index=False
    )
else:
    print(
        "GRU training skipped: too few valid sequences or fewer than two "
        "batteries reached the 80% SoH threshold."
    )

summary = discharge.groupby("battery").agg(
    discharge_cycles=("cycle", "count"),
    initial_capacity=("initial_capacity", "first"),
    final_capacity=("capacity", "last"),
    final_SoH=("SoH", "last"),
    minimum_SoH=("SoH", "min"),
    average_temperature=("temperature", "mean")
)

summary.to_csv(os.path.join(REPORTS, "battery_summary.csv"))

with open(os.path.join(REPORTS, "dataset_summary.txt"), "w") as file:
    file.write("NASA Lithium-Ion Battery Aging Dataset\n")
    file.write(f"Battery files processed: {', '.join(BATTERIES)}\n")
    file.write(f"Total operations: {len(df)}\n")
    file.write(f"Discharge records: {len(discharge)}\n")
    file.write(f"Charge records: {(df['type'] == 'charge').sum()}\n")
    file.write(f"Impedance records: {(df['type'] == 'impedance').sum()}\n")
    file.write("SoH = discharge capacity / first discharge capacity * 100\n")
    file.write("RUL target = observed discharge cycles until first 80% SoH crossing.\n")
    file.write("C-rate is an estimate based on a 2 Ah nominal capacity.\n")
    file.write("DoD is estimated by integrating measured discharge current over time.\n")
    file.write("Voltage differences compare separate battery experiments, not cells in one pack.\n")
    file.write("No frequency-resolved impedance data is available for a Nyquist plot.\n")
    file.write("No thermal runaway labels are available for thermal runaway prediction.\n")

print("\nFINAL BATTERY SUMMARY")
print(summary)
print("\nPROJECT COMPLETED")
print("Graphs:", GRAPHS)
print("Reports:", REPORTS)
print("Results:", RESULTS)
