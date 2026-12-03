
import os
import warnings
import numpy as np
import pandas as pd
import scipy.io
import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import statsmodels.formula.api as smf

warnings.filterwarnings("ignore")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "dataset", "Battery_DataSet")
OUT = os.path.join(ROOT, "outputs")
GRAPHS = os.path.join(OUT, "graphs")
REPORTS = os.path.join(OUT, "reports")
RESULTS = os.path.join(OUT, "results")

BATTERIES = ["B0005", "B0006", "B0007", "B0018"]
NOMINAL_CAPACITY = 2.0
RUL_THRESHOLD = 80.0
WINDOW_SIZE = 5

for folder in [GRAPHS, REPORTS, RESULTS]:
    os.makedirs(folder, exist_ok=True)


def unwrap(value):
    while isinstance(value, np.ndarray) and value.size == 1:
        value = value.reshape(-1)[0]
    return value


def get_field(structure, name):
    structure = unwrap(structure)

    if isinstance(structure, np.void) and structure.dtype.names:
        if name in structure.dtype.names:
            return unwrap(structure[name])

    if isinstance(structure, np.ndarray) and structure.dtype.names:
        if name in structure.dtype.names:
            return unwrap(structure[name])

    if isinstance(structure, dict):
        return unwrap(structure.get(name))

    return None


def get_text(value):
    value = unwrap(value)

    if value is None:
        return ""

    if isinstance(value, bytes):
        return value.decode(errors="ignore").strip()

    if isinstance(value, str):
        return value.strip()

    if isinstance(value, np.ndarray):
        if value.dtype.kind in ["U", "S"]:
            return "".join(str(x) for x in value.reshape(-1)).strip()
        if value.size == 1:
            return get_text(value.reshape(-1)[0])

    return str(value).strip()


def get_array(structure, name):
    value = get_field(structure, name)

    if value is None:
        return np.array([], dtype=float)

    try:
        array = np.asarray(value, dtype=float).squeeze()
        return array.reshape(-1)
    except (TypeError, ValueError):
        return np.array([], dtype=float)


def get_number(structure, name):
    values = get_array(structure, name)
    values = values[np.isfinite(values)]

    if len(values):
        return float(values[0])

    return np.nan


def extract_battery(battery_name):
    path = os.path.join(DATA, battery_name + ".mat")

    if not os.path.isfile(path):
        print("Missing dataset:", path)
        return []

    mat = scipy.io.loadmat(path)

    if battery_name not in mat:
        print("Missing MATLAB variable:", battery_name)
        return []

    battery = unwrap(mat[battery_name])
    operations = get_field(battery, "cycle")

    if operations is None:
        print("Could not read cycles from", battery_name)
        return []

    operations = np.asarray(operations, dtype=object).reshape(-1)

    discharge_number = 0
    charge_number = 0
    impedance_number = 0
    records = []

    for operation_number, operation in enumerate(operations, start=1):
        # New mat file format: operation is a tuple-like structure
        # op[0] = operation type (string), op[3] = structured data array
        kind = get_text(operation[0]).lower() if len(operation) > 0 else ""
        data = operation[3] if len(operation) > 3 and operation[3] is not None else None

        if data is None:
            continue

        voltage = get_array(data, "Voltage_measured")
        current = get_array(data, "Current_measured")
        temperature = get_array(data, "Temperature_measured")
        time_values = get_array(data, "Time")

        ambient = get_number(operation, "ambient_temperature")
        capacity = get_number(data, "Capacity")
        resistance = get_number(data, "Re")
        rct = get_number(data, "Rct")

        if kind == "discharge":
            discharge_number += 1
            cycle_number = discharge_number
        elif kind == "charge":
            charge_number += 1
            cycle_number = charge_number
        elif kind == "impedance":
            impedance_number += 1
            cycle_number = impedance_number
        else:
            continue

        mean_voltage = np.nanmean(voltage) if len(voltage) else np.nan
        mean_current = np.nanmean(current) if len(current) else np.nan
        mean_temperature = np.nanmean(temperature) if len(temperature) else np.nan

        estimated_dod = np.nan

        if kind == "discharge" and len(current) > 1 and len(time_values) == len(current):
            valid = np.isfinite(current) & np.isfinite(time_values)

            if valid.sum() > 1:
                times = time_values[valid]
                currents = np.abs(current[valid])
                order = np.argsort(times)
                times = times[order]
                currents = currents[order]

                if times[-1] > times[0]:
                    discharged_ah = np.trapezoid(currents, times) / 3600.0
                    estimated_dod = min(
                        100.0,
                        discharged_ah / NOMINAL_CAPACITY * 100.0
                    )

        records.append({
            "battery": battery_name,
            "operation": operation_number,
            "type": kind,
            "cycle": cycle_number,
            "capacity": capacity if kind == "discharge" else np.nan,
            "voltage": mean_voltage,
            "current": mean_current,
            "temperature": mean_temperature,
            "ambient_temperature": ambient,
            "resistance": resistance,
            "Rct": rct,
            "estimated_DoD": estimated_dod,
            "voltage_curve": voltage,
            "current_curve": current,
            "temperature_curve": temperature,
            "time_curve": time_values
        })

    discharge_records = [
        record for record in records
        if record["type"] == "discharge"
    ]

    impedance_records = [
        record for record in records
        if record["type"] == "impedance"
    ]

    for record in discharge_records:
        if impedance_records:
            nearest = min(
                impedance_records,
                key=lambda item: abs(item["operation"] - record["operation"])
            )
            record["resistance"] = nearest["resistance"]
            record["Rct"] = nearest["Rct"]
            record["impedance_operation"] = nearest["operation"]
        else:
            record["impedance_operation"] = np.nan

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

    def check_imbalance(self, limit=0.15):
        values = np.array(
            [cell.voltage for cell in self.cells],
            dtype=float
        )
        values = values[np.isfinite(values)]

        if len(values) > 1 and np.ptp(values) > limit:
            raise CellImbalanceFaultError(
                "Cell voltage imbalance detected in " + self.module_id
            )

        return True


class Pack:
    def __init__(self, modules):
        self.modules = list(modules)

    def check_pack(self):
        for module in self.modules:
            module.check_imbalance()

        return True


def rolling_mean_strided(values, window=WINDOW_SIZE):
    values = np.ascontiguousarray(values, dtype=float)

    if len(values) < window:
        return np.array([], dtype=float)

    shape = (len(values) - window + 1, window)
    strides = (values.strides[0], values.strides[0])

    windows = np.lib.stride_tricks.as_strided(
        values,
        shape=shape,
        strides=strides,
        writeable=False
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

            for i in range(n):
                sum_x += x_values[i]
                sum_y += y_values[i]
                sum_xx += x_values[i] * x_values[i]
                sum_xy += x_values[i] * y_values[i]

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


def run_audit(data):
    try:
        from bms_audit import audit_dataframe
        result = audit_dataframe(data)
    except Exception:
        required = [
            "battery",
            "cycle",
            "capacity",
            "SoH",
            "temperature",
            "voltage"
        ]

        result = {
            "rows": len(data),
            "missing_values": data[required].isna().sum().to_dict(),
            "duplicate_rows": int(data.duplicated().sum()),
            "invalid_capacity_rows": int((data["capacity"] <= 0).sum()),
            "invalid_soh_rows": int(
                ((data["SoH"] < 0) | (data["SoH"] > 150)).sum()
            )
        }

    with open(os.path.join(REPORTS, "data_audit.txt"), "w") as file:
        for key, value in result.items():
            file.write(f"{key}: {value}\n")

    print("Data audit completed.")
    print(result)


print("Loading NASA battery dataset")

all_records = []

for battery_name in BATTERIES:
    print("Reading", battery_name)
    all_records.extend(extract_battery(battery_name))

if not all_records:
    raise SystemExit(
        "No data loaded. Check dataset/Battery_DataSet and the MATLAB files."
    )

df = pd.DataFrame(all_records)

for column in [
    "capacity",
    "voltage",
    "current",
    "temperature",
    "ambient_temperature",
    "resistance",
    "Rct",
    "estimated_DoD"
]:
    df[column] = pd.to_numeric(df[column], errors="coerce")

df.to_csv(
    os.path.join(RESULTS, "battery_operations.csv"),
    index=False
)

discharge = df[df["type"] == "discharge"].copy()
discharge = discharge.dropna(subset=["capacity"])
discharge = discharge.sort_values(
    ["battery", "cycle"]
).reset_index(drop=True)

if discharge.empty:
    raise SystemExit("No discharge capacity data was found.")

discharge["initial_capacity"] = discharge.groupby(
    "battery"
)["capacity"].transform("first")

discharge["SoH"] = (
    discharge["capacity"] / discharge["initial_capacity"]
) * 100.0

discharge["capacity_fade"] = 100.0 - discharge["SoH"]
discharge["estimated_C_rate"] = (
    discharge["current"].abs() / NOMINAL_CAPACITY
)

valid_resistance = discharge[
    np.isfinite(discharge["resistance"]) &
    (discharge["resistance"] > 0)
]["resistance"]

if len(valid_resistance):
    resistance_fallback = float(valid_resistance.median())
else:
    resistance_fallback = np.nan

discharge["heat_generation_estimate_W"] = np.nan

valid_heat = (
    np.isfinite(discharge["current"]) &
    np.isfinite(discharge["resistance"]) &
    (discharge["resistance"] > 0)
)

try:
    from numba import vectorize, float64

    @vectorize([float64(float64, float64)])
    def heat_generation(current_value, resistance_value):
        return current_value * current_value * resistance_value

    discharge.loc[valid_heat, "heat_generation_estimate_W"] = heat_generation(
        discharge.loc[valid_heat, "current"].abs().to_numpy(dtype=float),
        discharge.loc[valid_heat, "resistance"].to_numpy(dtype=float)
    )

except Exception:
    discharge.loc[valid_heat, "heat_generation_estimate_W"] = (
        discharge.loc[valid_heat, "current"].abs() ** 2 *
        discharge.loc[valid_heat, "resistance"]
    )

discharge.to_csv(
    os.path.join(RESULTS, "capacity_fade.csv"),
    index=False
)

print("\nUNIT I: Object-oriented battery management")

pack_modules = []

for battery_name, battery_data in discharge.groupby("battery"):
    first_voltage = battery_data.iloc[0]["voltage"]

    cell = Cell(battery_name, NOMINAL_CAPACITY)

    if np.isfinite(first_voltage):
        cell.update_voltage(first_voltage)

    pack_modules.append(
        Module(battery_name + "_module", [cell])
    )

pack = Pack(pack_modules)

try:
    pack.check_pack()
    print("Logical battery pack check: NORMAL")
except CellImbalanceFaultError as error:
    print(error)

charge_records = df[df["type"] == "charge"]

if not charge_records.empty:
    sample = charge_records.iloc[0]

    charge_cycle = ChargeCycle(
        sample["voltage_curve"],
        sample["current_curve"],
        sample["temperature_curve"],
        sample["time_curve"]
    )

    print("ChargeCycle created:", len(charge_cycle.voltage), "voltage samples")

print("Discharge cycles extracted:", len(discharge))

print("\nUNIT II: Statsmodels and Scikit-learn")

model_data = discharge.copy()

model_data["ambient_temperature"] = model_data[
    "ambient_temperature"
].fillna(model_data["temperature"])

# Only replace inf values in numeric columns, not in array columns
numeric_cols = model_data.select_dtypes(include=[np.number]).columns
for col in numeric_cols:
    model_data[col] = model_data[col].replace(
        [np.inf, -np.inf],
        np.nan
    )

stat_data = model_data.dropna(
    subset=[
        "capacity_fade",
        "estimated_C_rate",
        "estimated_DoD",
        "ambient_temperature"
    ]
).copy()

if len(stat_data) >= 15:
    try:
        statistical_model = smf.ols(
            "capacity_fade ~ estimated_C_rate + estimated_DoD + "
            "bs(ambient_temperature, df=3) + "
            "estimated_C_rate:estimated_DoD",
            data=stat_data
        ).fit()

        with open(
            os.path.join(REPORTS, "statistical_model.txt"),
            "w"
        ) as file:
            file.write(statistical_model.summary().as_text())

        print(statistical_model.summary())

    except Exception as error:
        print("Statistical model could not be fitted:", error)
else:
    print("Not enough complete records for the statistical model.")

features = [
    "temperature",
    "ambient_temperature",
    "estimated_C_rate",
    "estimated_DoD",
    "resistance",
    "Rct"
]

ml_data = model_data.dropna(subset=["SoH"]).copy()
ml_data[features] = ml_data[features].replace(
    [np.inf, -np.inf],
    np.nan
)

if ml_data["battery"].nunique() >= 2 and len(ml_data) >= 12:
    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.25,
        random_state=42
    )

    train_index, test_index = next(
        splitter.split(
            ml_data[features],
            ml_data["SoH"],
            groups=ml_data["battery"]
        )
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

    mae = mean_absolute_error(y_test, predictions)
    mse = mean_squared_error(y_test, predictions)

    print("Test batteries:", sorted(
        ml_data.iloc[test_index]["battery"].unique()
    ))
    print("SoH MAE:", mae)
    print("SoH MSE:", mse)

    if len(y_test) > 1 and y_test.nunique() > 1:
        print("SoH R2:", r2_score(y_test, predictions))

    prediction_table = ml_data.iloc[test_index][
        ["battery", "cycle", "SoH"]
    ].copy()

    prediction_table["predicted_SoH"] = predictions

    prediction_table.to_csv(
        os.path.join(RESULTS, "soh_test_predictions.csv"),
        index=False
    )

    with open(
        os.path.join(REPORTS, "soh_model_metrics.txt"),
        "w"
    ) as file:
        file.write(f"MAE: {mae}\n")
        file.write(f"MSE: {mse}\n")
        if len(y_test) > 1 and y_test.nunique() > 1:
            file.write(f"R2: {r2_score(y_test, predictions)}\n")

else:
    print("Not enough battery groups for grouped machine-learning validation.")

print("\nUNIT III: Numerical computing")

battery_voltage = discharge.groupby(
    "battery"
)["voltage"].mean().dropna()

if len(battery_voltage) > 1:
    voltage_values = battery_voltage.to_numpy(dtype=float)
    voltage_difference = np.subtract.outer(
        voltage_values,
        voltage_values
    )

    voltage_table = pd.DataFrame(
        voltage_difference,
        index=battery_voltage.index,
        columns=battery_voltage.index
    )

    voltage_table.to_csv(
        os.path.join(RESULTS, "battery_voltage_difference.csv")
    )

    plt.figure(figsize=(7, 5))
    sns.heatmap(
        voltage_table,
        annot=True,
        fmt=".4f",
        cmap="coolwarm",
        center=0
    )
    plt.title("Voltage Difference Between Battery Experiments")
    plt.xlabel("Battery")
    plt.ylabel("Battery")
    save_plot(
        os.path.join(GRAPHS, "battery_voltage_difference.png")
    )

rolling_rows = []

for battery_name, battery_data in discharge.groupby("battery"):
    resistance_values = battery_data[
        "resistance"
    ].dropna().to_numpy(dtype=float)

    rolling_values = rolling_mean_strided(
        resistance_values,
        WINDOW_SIZE
    )

    for index, value in enumerate(rolling_values, start=1):
        rolling_rows.append({
            "battery": battery_name,
            "window": index,
            "rolling_resistance": value
        })

rolling_frame = pd.DataFrame(rolling_rows)

rolling_frame.to_csv(
    os.path.join(RESULTS, "rolling_resistance.csv"),
    index=False
)

print("Rolling resistance calculated.")

print("\nUNIT IV: HDF5 and equivalent circuit")

hdf5_path = os.path.join(
    RESULTS,
    "battery_curves.h5"
)

with h5py.File(hdf5_path, "w") as h5:
    for record in all_records:
        if record["type"] not in ["charge", "discharge"]:
            continue

        battery_group = h5.require_group(record["battery"])
        cycle_name = f"{record['type']}_{int(record['cycle']):04d}"

        if cycle_name in battery_group:
            del battery_group[cycle_name]

        cycle_group = battery_group.create_group(cycle_name)

        cycle_group.create_dataset(
            "voltage",
            data=record["voltage_curve"]
        )
        cycle_group.create_dataset(
            "current",
            data=record["current_curve"]
        )
        cycle_group.create_dataset(
            "temperature",
            data=record["temperature_curve"]
        )
        cycle_group.create_dataset(
            "time",
            data=record["time_curve"]
        )

print("HDF5 cycle curves saved.")

fit_rows = []

for battery_name, battery_data in discharge.groupby("battery"):
    resistance_fit, open_voltage = fit_equivalent_circuit(
        battery_data["current"].to_numpy(dtype=float),
        battery_data["voltage"].to_numpy(dtype=float)
    )

    fit_rows.append({
        "battery": battery_name,
        "estimated_series_resistance": resistance_fit,
        "estimated_open_voltage": open_voltage
    })

fit_frame = pd.DataFrame(fit_rows)

fit_frame.to_csv(
    os.path.join(RESULTS, "equivalent_circuit_parameters.csv"),
    index=False
)

print(fit_frame)

plt.figure(figsize=(10, 5))

for battery_name, battery_data in discharge.groupby("battery"):
    plt.plot(
        battery_data["cycle"],
        battery_data["SoH"],
        label=battery_name
    )

plt.axhline(
    RUL_THRESHOLD,
    linestyle="--",
    label="80% SoH threshold"
)
plt.xlabel("Discharge cycle")
plt.ylabel("State of Health (%)")
plt.title("Battery State of Health")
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
plt.ylabel("Capacity (Ah)")
plt.title("Capacity Degradation")
plt.legend()
save_plot(os.path.join(GRAPHS, "capacity_fade.png"))

temperature_table = discharge.pivot_table(
    index="battery",
    columns="cycle",
    values="temperature",
    aggfunc="mean"
)

plt.figure(figsize=(13, 5))
sns.heatmap(temperature_table, cmap="coolwarm")
plt.xlabel("Discharge cycle")
plt.ylabel("Battery")
plt.title("Discharge Temperature Heatmap")
save_plot(os.path.join(GRAPHS, "temperature_heatmap.png"))

plt.figure(figsize=(10, 5))

for battery_name, battery_data in discharge.groupby("battery"):
    resistance_data = battery_data.dropna(subset=["resistance"])

    if not resistance_data.empty:
        plt.plot(
            resistance_data["cycle"],
            resistance_data["resistance"],
            label=battery_name
        )

plt.xlabel("Discharge cycle")
plt.ylabel("Resistance (ohm)")
plt.title("Internal Resistance Trend")
plt.legend()
save_plot(os.path.join(GRAPHS, "internal_resistance.png"))

impedance_data = df[df["type"] == "impedance"].copy()

plt.figure(figsize=(10, 5))

for battery_name, battery_data in impedance_data.groupby("battery"):
    resistance_data = battery_data.dropna(subset=["Rct"])

    if not resistance_data.empty:
        plt.plot(
            np.arange(1, len(resistance_data) + 1),
            resistance_data["Rct"],
            label=battery_name
        )

plt.xlabel("Impedance measurement")
plt.ylabel("Rct (ohm)")
plt.title("Charge Transfer Resistance")
plt.legend()
save_plot(os.path.join(GRAPHS, "charge_transfer_resistance.png"))

if not rolling_frame.empty:
    plt.figure(figsize=(10, 5))

    for battery_name, battery_data in rolling_frame.groupby("battery"):
        plt.plot(
            battery_data["window"],
            battery_data["rolling_resistance"],
            label=battery_name
        )

    plt.xlabel("Rolling window")
    plt.ylabel("Resistance (ohm)")
    plt.title("Rolling Internal Resistance")
    plt.legend()
    save_plot(os.path.join(GRAPHS, "rolling_resistance.png"))

heat_data = discharge.dropna(
    subset=["heat_generation_estimate_W"]
)

if not heat_data.empty:
    plt.figure(figsize=(10, 5))

    for battery_name, battery_data in heat_data.groupby("battery"):
        plt.plot(
            battery_data["cycle"],
            battery_data["heat_generation_estimate_W"],
            label=battery_name
        )

    plt.xlabel("Discharge cycle")
    plt.ylabel("Estimated heat generation (W)")
    plt.title("Electro-Thermal Heat Generation")
    plt.legend()
    save_plot(os.path.join(GRAPHS, "heat_generation.png"))

print("Nyquist plot is unavailable because the selected data does not contain frequency-resolved complex impedance.")

print("\nUNIT V: Fleet telemetry and machine learning")

telemetry_columns = [
    "battery",
    "cycle",
    "capacity",
    "SoH",
    "capacity_fade",
    "voltage",
    "current",
    "temperature",
    "ambient_temperature",
    "resistance",
    "Rct",
    "estimated_C_rate",
    "estimated_DoD",
    "heat_generation_estimate_W"
]

telemetry = discharge[telemetry_columns].copy()

telemetry.to_csv(
    os.path.join(RESULTS, "fleet_telemetry.csv"),
    index=False
)

try:
    telemetry.to_parquet(
        os.path.join(RESULTS, "fleet_telemetry.parquet"),
        index=False
    )
    print("Parquet file saved.")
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

    fleet_summary.show()

    fleet_summary.write.mode("overwrite").parquet(
        os.path.join(RESULTS, "pyspark_fleet_summary")
    )

    spark.stop()

except Exception as error:
    print("PySpark section skipped:", error)

print("\nRUL MODEL TRAINING")

rul_data = discharge.sort_values(
    ["battery", "cycle"]
).copy()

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

rul_data.to_csv(
    os.path.join(RESULTS, "rul_dataset.csv"),
    index=False
)

sequence_length = 10
sequence_records = []

for battery_name, battery_data in rul_data.groupby("battery"):
    if battery_name not in crossing_batteries:
        continue

    battery_data = battery_data.sort_values("cycle").reset_index(drop=True)
    battery_data = battery_data.dropna(subset=["RUL", "SoH"])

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
    sequence_batteries = sorted(
        set(item["battery"] for item in sequence_records)
    )

    test_battery = sequence_batteries[-1]

    train_sequences = [
        item for item in sequence_records
        if item["battery"] != test_battery
    ]

    test_sequences = [
        item for item in sequence_records
        if item["battery"] == test_battery
    ]

    X_train = np.array(
        [item["sequence"] for item in train_sequences],
        dtype=np.float32
    )

    y_train = np.array(
        [item["RUL"] for item in train_sequences],
        dtype=np.float32
    )

    X_test = np.array(
        [item["sequence"] for item in test_sequences],
        dtype=np.float32
    )

    y_test = np.array(
        [item["RUL"] for item in test_sequences],
        dtype=np.float32
    )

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
                result, hidden = self.gru(values)
                return self.output(result[:, -1, :]).squeeze(1)

        torch.manual_seed(42)

        torch_model = BatteryGRU()
        optimizer = torch.optim.Adam(
            torch_model.parameters(),
            lr=0.01
        )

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
                output = torch_model(batch_x)
                loss = loss_function(output, batch_y)
                loss.backward()
                optimizer.step()

        torch_model.eval()

        with torch.no_grad():
            torch_predictions = torch_model(
                torch.tensor(X_test)
            ).numpy()

        torch_mae = mean_absolute_error(
            y_test,
            torch_predictions
        )

        torch.save(
            torch_model.state_dict(),
            os.path.join(RESULTS, "battery_gru.pth")
        )

        with open(
            os.path.join(REPORTS, "pytorch_gru_metrics.txt"),
            "w"
        ) as file:
            file.write(f"Test battery: {test_battery}\n")
            file.write(f"MAE: {torch_mae}\n")

        print("PyTorch GRU MAE:", torch_mae)

    except Exception as error:
        print("PyTorch GRU skipped:", error)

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

        keras_model.compile(
            optimizer="adam",
            loss="mse",
            metrics=["mae"]
        )

        keras_model.fit(
            X_train,
            y_train,
            epochs=40,
            batch_size=32,
            verbose=0
        )

        keras_predictions = keras_model.predict(
            X_test,
            verbose=0
        ).reshape(-1)

        keras_mae = mean_absolute_error(
            y_test,
            keras_predictions
        )

        keras_model.save(
            os.path.join(RESULTS, "battery_keras_gru.keras")
        )

        with open(
            os.path.join(REPORTS, "keras_gru_metrics.txt"),
            "w"
        ) as file:
            file.write(f"Test battery: {test_battery}\n")
            file.write(f"MAE: {keras_mae}\n")

        print("Keras GRU MAE:", keras_mae)

    except Exception as error:
        print("Keras GRU skipped:", error)

    pd.DataFrame({
        "actual_RUL": y_test,
        "test_battery": test_battery
    }).to_csv(
        os.path.join(RESULTS, "rul_test_targets.csv"),
        index=False
    )

else:
    print(
        "RUL training skipped because there are not enough batteries "
        "with observed 80% SoH threshold crossings."
    )

print("\nDATA AUDIT")

run_audit(discharge)

summary = discharge.groupby("battery").agg(
    discharge_cycles=("cycle", "count"),
    initial_capacity=("initial_capacity", "first"),
    final_capacity=("capacity", "last"),
    final_SoH=("SoH", "last"),
    minimum_SoH=("SoH", "min"),
    average_temperature=("temperature", "mean")
)

summary.to_csv(
    os.path.join(REPORTS, "battery_summary.csv")
)

with open(
    os.path.join(REPORTS, "dataset_summary.txt"),
    "w"
) as file:
    file.write("NASA Lithium-Ion Battery Aging Dataset\n")
    file.write(f"Battery files: {', '.join(BATTERIES)}\n")
    file.write(f"Total operations: {len(df)}\n")
    file.write(f"Charge records: {(df['type'] == 'charge').sum()}\n")
    file.write(f"Discharge records: {(df['type'] == 'discharge').sum()}\n")
    file.write(f"Impedance records: {(df['type'] == 'impedance').sum()}\n")
    file.write("SoH = measured discharge capacity / initial discharge capacity * 100\n")
    file.write("RUL = observed discharge cycles until the first 80% SoH crossing.\n")
    file.write("C-rate uses an assumed nominal capacity of 2 Ah.\n")
    file.write("DoD is estimated by integrating measured discharge current.\n")
    file.write("The battery files are separate single-cell experiments.\n")
    file.write("The voltage difference matrix compares separate experiments.\n")
    file.write("Nyquist plotting requires frequency-resolved complex impedance.\n")
    file.write("The selected data does not contain thermal runaway event labels.\n")

print("\nFINAL BATTERY SUMMARY")
print(summary)

print("Graphs:", GRAPHS)
print("Reports:", REPORTS)
print("Results:", RESULTS)
