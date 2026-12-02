
import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import scipy.io
import h5py

from scipy.optimize import curve_fit
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

warnings.filterwarnings("ignore")

# ---------------- PROJECT PATHS ----------------

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "dataset", "Battery_DataSet")
OUT = os.path.join(ROOT, "outputs")

GRAPHS = os.path.join(OUT, "graphs")
REPORTS = os.path.join(OUT, "reports")
RESULTS = os.path.join(OUT, "results")

for folder in [GRAPHS, REPORTS, RESULTS]:
    os.makedirs(folder, exist_ok=True)

BATTERIES = ["B0005", "B0006", "B0007", "B0018"]


# ---------------- UNIT I: OOP BMS ----------------

class CellImbalanceFaultError(Exception):
    pass


class ChargeCycle:
    def __init__(self, voltage, current, temperature, time):
        self.voltage = voltage
        self.current = current
        self.temperature = temperature
        self.time = time


class Cell:
    def __init__(self, cell_id, capacity):
        self.cell_id = cell_id
        self.capacity = capacity
        self.voltage = 0

    def update_voltage(self, voltage):
        self.voltage = voltage


class Module:
    def __init__(self, module_id, cells):
        self.module_id = module_id
        self.cells = cells

    def check_imbalance(self, limit=0.15):
        voltages = [c.voltage for c in self.cells]
        if voltages and max(voltages) - min(voltages) > limit:
            raise CellImbalanceFaultError(
                "Cell voltage imbalance detected!"
            )


class Pack:
    def __init__(self, modules):
        self.modules = modules

    def check_pack(self):
        for module in self.modules:
            module.check_imbalance()


# ---------------- DATA EXTRACTION ----------------

def extract_battery(filename):
    path = os.path.join(DATA, filename + ".mat")

    if not os.path.exists(path):
        print("Missing dataset:", path)
        return []

    mat = scipy.io.loadmat(path)
    battery = mat[filename][0, 0]
    cycles = battery["cycle"][0]

    records = []

    for index, cycle in enumerate(cycles):
        kind = cycle["type"][0]

        if isinstance(kind, np.ndarray):
            kind = kind[0]

        kind = str(kind)

        values = cycle["data"][0, 0]

        def get_field(name):
            try:
                return np.asarray(values[name][0]).flatten()
            except Exception:
                return np.array([])

        capacity = np.nan
        if kind == "discharge":
            cap = get_field("Capacity")
            if len(cap):
                capacity = float(cap[-1])

        voltage = get_field("Voltage_measured")
        current = get_field("Current_measured")
        temperature = get_field("Temperature_measured")
        time = get_field("Time")

        resistance = np.nan
        try:
            resistance_data = get_field("Re")
            if len(resistance_data):
                resistance = float(np.nanmean(resistance_data))
        except Exception:
            pass

        records.append({
            "battery": filename,
            "cycle": index + 1,
            "type": kind,
            "capacity": capacity,
            "voltage": float(np.nanmean(voltage)) if len(voltage) else np.nan,
            "current": float(np.nanmean(current)) if len(current) else np.nan,
            "temperature": float(np.nanmean(temperature)) if len(temperature) else np.nan,
            "resistance": resistance,
            "voltage_curve": voltage,
            "current_curve": current,
            "temperature_curve": temperature,
            "time_curve": time
        })

    return records


# ---------------- LOAD DATA ----------------

all_records = []

for battery in BATTERIES:
    print("Reading", battery)
    all_records.extend(extract_battery(battery))

df = pd.DataFrame(all_records)

if df.empty:
    raise SystemExit("No data loaded. Check the dataset folder and MAT files.")

df.to_csv(os.path.join(RESULTS, "battery_cycles.csv"), index=False)

print("\nDataset loaded successfully")
print(df.groupby(["battery", "type"]).size())


# ---------------- UNIT I: CAPACITY FADE ----------------

discharge = df[df["type"] == "discharge"].copy()

discharge = discharge.dropna(subset=["capacity"])
discharge = discharge.sort_values(["battery", "cycle"])

discharge["initial_capacity"] = (
    discharge.groupby("battery")["capacity"].transform("first")
)

discharge["SoH"] = (
    discharge["capacity"] / discharge["initial_capacity"]
) * 100

discharge["capacity_fade"] = 100 - discharge["SoH"]

print("\nCapacity and SoH:")
print(discharge[["battery", "cycle", "capacity", "SoH"]].head())

discharge.to_csv(
    os.path.join(RESULTS, "capacity_fade.csv"),
    index=False
)


# Demonstrate OOP battery pack

cells = [
    Cell("C1", 2.0),
    Cell("C2", 2.0),
    Cell("C3", 2.0)
]

for cell, voltage in zip(cells, [4.1, 4.08, 4.09]):
    cell.update_voltage(voltage)

module = Module("M1", cells)
pack = Pack([module])

try:
    pack.check_pack()
    print("\nBattery pack status: NORMAL")
except CellImbalanceFaultError as error:
    print(error)


# ---------------- UNIT II: STATISTICAL MODELLING ----------------

print("\nUNIT II: Statistical modelling")

model_data = discharge.copy()

model_data["C_rate"] = (
    model_data["current"].abs() / 2.0
)

model_data["DoD"] = 100 - model_data["SoH"]

model_data = model_data.dropna(
    subset=["SoH", "temperature", "C_rate", "DoD"]
)

if len(model_data) > 5:
    X = model_data[["temperature", "C_rate", "DoD"]]
    y = model_data["SoH"]

    model = LinearRegression()
    model.fit(X, y)

    predictions = model.predict(X)

    print("R2 Score:", r2_score(y, predictions))
    print("MSE:", mean_squared_error(y, predictions))

    model_data["predicted_SoH"] = predictions
    model_data.to_csv(
        os.path.join(RESULTS, "soh_predictions.csv"),
        index=False
    )

    try:
        import statsmodels.formula.api as smf

        formula = (
            "SoH ~ C_rate + DoD + "
            "bs(temperature, df=3)"
        )

        statistical_model = smf.ols(
            formula, data=model_data
        ).fit()

        with open(
            os.path.join(REPORTS, "statistical_model.txt"), "w"
        ) as file:
            file.write(statistical_model.summary().as_text())

        print(statistical_model.summary())

    except Exception as error:
        print("Statsmodels section skipped:", error)


# ---------------- UNIT III: NUMERICAL COMPUTING ----------------

print("\nUNIT III: Numerical computing")

# Voltage divergence matrix using outer operation

voltages = np.array([4.10, 4.08, 4.05, 4.02])

divergence = np.subtract.outer(voltages, voltages)

np.savetxt(
    os.path.join(RESULTS, "voltage_divergence.csv"),
    divergence,
    delimiter=","
)

print("Voltage divergence matrix:\n", divergence)


# Rolling resistance window

def rolling_mean(data, window=5):
    if len(data) < window:
        return np.array([])

    shape = (len(data) - window + 1, window)
    strides = (data.strides[0], data.strides[0])

    windows = np.lib.stride_tricks.as_strided(
        data, shape=shape, strides=strides
    )

    return windows.mean(axis=1)


resistance = discharge["resistance"].dropna().to_numpy()

if len(resistance) >= 5:
    rolling_resistance = rolling_mean(resistance, 5)
    np.savetxt(
        os.path.join(RESULTS, "rolling_resistance.csv"),
        rolling_resistance,
        delimiter=","
    )


# Electro-thermal heat generation

try:
    from numba import vectorize, float64

    @vectorize([float64(float64, float64)])
    def heat_generation(current, resistance):
        return current * current * resistance

    current_values = np.abs(discharge["current"].fillna(0).to_numpy())
    resistance_values = np.nan_to_num(
        discharge["resistance"].to_numpy(),
        nan=0.05
    )

    heat = heat_generation(current_values, resistance_values)

    discharge["heat_estimate"] = heat

except Exception:
    print("Numba unavailable; using NumPy.")
    current_values = np.abs(discharge["current"].fillna(0).to_numpy())
    resistance_values = np.nan_to_num(
        discharge["resistance"].to_numpy(),
        nan=0.05
    )
    discharge["heat_estimate"] = (
        current_values ** 2 * resistance_values
    )


# ---------------- UNIT IV: HDF5 STORAGE ----------------

print("\nUNIT IV: HDF5 storage")

hdf5_path = os.path.join(RESULTS, "battery_curves.h5")

with h5py.File(hdf5_path, "w") as h5:
    for record in all_records:
        if record["type"] not in ["charge", "discharge"]:
            continue

        group = h5.require_group(record["battery"])

        name = "cycle_" + str(record["cycle"])

        group.create_dataset(
            name + "_voltage",
            data=record["voltage_curve"]
        )

        group.create_dataset(
            name + "_current",
            data=record["current_curve"]
        )

        group.create_dataset(
            name + "_temperature",
            data=record["temperature_curve"]
        )

print("HDF5 data saved:", hdf5_path)


# Equivalent circuit resistance fitting

def voltage_model(current, resistance, voltage_open):
    return voltage_open - current * resistance


try:
    current_data = discharge["current"].dropna().to_numpy()
    voltage_data = discharge["voltage"].dropna().to_numpy()

    size = min(len(current_data), len(voltage_data))

    if size > 2:
        parameters, _ = curve_fit(
            voltage_model,
            current_data[:size],
            voltage_data[:size],
            maxfev=5000
        )

        print("Estimated resistance:", parameters[0])
        print("Estimated open circuit voltage:", parameters[1])

except Exception as error:
    print("Equivalent circuit fitting skipped:", error)


# ---------------- UNIT IV: VISUALIZATION ----------------

sns.set_theme(style="whitegrid")

# Capacity fade graph

plt.figure(figsize=(9, 5))

for battery in BATTERIES:
    data = discharge[discharge["battery"] == battery]
    plt.plot(data["cycle"], data["SoH"], label=battery)

plt.xlabel("Cycle")
plt.ylabel("State of Health (%)")
plt.title("Battery State of Health")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(GRAPHS, "soh_trajectory.png"))
plt.close()


# Capacity graph

plt.figure(figsize=(9, 5))

for battery in BATTERIES:
    data = discharge[discharge["battery"] == battery]
    plt.plot(data["cycle"], data["capacity"], label=battery)

plt.xlabel("Cycle")
plt.ylabel("Capacity (Ah)")
plt.title("Battery Capacity Degradation")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(GRAPHS, "capacity_fade.png"))
plt.close()


# Temperature heatmap

temperature_table = df.pivot_table(
    index="battery",
    columns="cycle",
    values="temperature",
    aggfunc="mean"
)

plt.figure(figsize=(12, 4))
sns.heatmap(temperature_table, cmap="coolwarm")
plt.title("Battery Temperature Heatmap")
plt.tight_layout()
plt.savefig(os.path.join(GRAPHS, "temperature_heatmap.png"))
plt.close()


# Voltage divergence heatmap

plt.figure(figsize=(6, 5))
sns.heatmap(
    divergence,
    annot=True,
    cmap="coolwarm",
    xticklabels=["C1", "C2", "C3", "C4"],
    yticklabels=["C1", "C2", "C3", "C4"]
)
plt.title("Cell Voltage Divergence")
plt.tight_layout()
plt.savefig(os.path.join(GRAPHS, "voltage_divergence.png"))
plt.close()


# ---------------- UNIT V: PARQUET AND OPTIONAL ML ----------------

print("\nUNIT V: Big data and machine learning")

try:
    import pyarrow

    parquet_path = os.path.join(RESULTS, "fleet_telemetry.parquet")
    discharge.drop(
        columns=[
            "voltage_curve", "current_curve",
            "temperature_curve", "time_curve"
        ],
        errors="ignore"
    ).to_parquet(parquet_path, index=False)

    print("Parquet saved:", parquet_path)

except Exception as error:
    print("Parquet section skipped:", error)


# PySpark aggregation (optional)

try:
    from pyspark.sql import SparkSession
    from pyspark.sql.functions import avg, max

    spark = (
        SparkSession.builder
        .appName("EVBatteryBMS")
        .getOrCreate()
    )

    spark_df = spark.createDataFrame(
        discharge.drop(
            columns=[
                "voltage_curve", "current_curve",
                "temperature_curve", "time_curve"
            ],
            errors="ignore"
        )
    )

    fleet_summary = spark_df.groupBy("battery").agg(
        avg("SoH").alias("average_SoH"),
        max("capacity").alias("maximum_capacity")
    )

    fleet_summary.show()

    fleet_summary.write.mode("overwrite").parquet(
        os.path.join(RESULTS, "fleet_summary")
    )

    spark.stop()

except Exception as error:
    print("PySpark unavailable; skipped:", error)


# Optional GRU model with PyTorch

try:
    import torch
    import torch.nn as nn

    class BatteryGRU(nn.Module):
        def __init__(self):
            super().__init__()
            self.gru = nn.GRU(
                input_size=1,
                hidden_size=16,
                batch_first=True
            )
            self.output = nn.Linear(16, 1)

        def forward(self, x):
            result, _ = self.gru(x)
            return self.output(result[:, -1, :])

    print("PyTorch GRU model defined successfully.")

except Exception:
    print("PyTorch not installed; GRU section skipped.")


# Optional GRU model with TensorFlow / Keras

try:
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import GRU, Dense

    keras_model = Sequential([
        GRU(16, input_shape=(10, 1)),
        Dense(1)
    ])

    keras_model.compile(
        optimizer="adam",
        loss="mse"
    )

    print("Keras GRU model defined successfully.")

except Exception:
    print("TensorFlow not installed; Keras GRU section skipped.")


# ---------------- FINAL SUMMARY ----------------

summary = discharge.groupby("battery").agg(
    total_discharge_cycles=("cycle", "count"),
    initial_capacity=("initial_capacity", "first"),
    final_capacity=("capacity", "last"),
    final_SoH=("SoH", "last")
)

summary.to_csv(
    os.path.join(REPORTS, "battery_summary.csv")
)

print("\nFINAL BATTERY SUMMARY")
print(summary)

print("\nPROJECT COMPLETED")
print("Graphs:", GRAPHS)
print("Reports:", REPORTS)
print("Results:", RESULTS)

