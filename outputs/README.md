# Outputs Directory

This directory contains all generated graphs, reports, and analysis results from the NASA Battery BMS analysis.

## Graphs (`graphs/`)

### Degradation Analysis
| File | Title | Description |
|------|-------|-------------|
| `01_capacity_degradation.png` | Real Battery Capacity Degradation | Discharge capacity over recorded cycles for B0005, B0006, B0007, B0018 |
| `02_soh_trajectory.png` | Battery State of Health Trajectory | SoH (%) over cycles with 80% end-of-life reference line |
| `03_capacity_fade.png` | Capacity Fade Over Time | Percentage of capacity lost per cycle |
| `04_capacity_fade_comparison.png` | Capacity Fade Across Battery Cycles | Comparative fade rates between all four batteries |

### Thermal & Electrical Analysis
| File | Title | Description |
|------|-------|-------------|
| `05_temperature_heatmap.png` | Measured Battery Temperature Heatmap | Temperature across discharge operations for each battery |
| `06_current_temperature_trends.png` | Current & Temperature Trends | Mean discharge current and temperature over recorded cycles |
| `07_impedance_resistance_trends.png` | Electrolyte & Charge Transfer Resistance | Re and Rct evolution from impedance measurements |
| `08_voltage_divergence.png` | Voltage Divergence Matrix | Inter-battery voltage divergence at measured points |

### Per-Battery Voltage Curves
| File | Title | Description |
|------|-------|-------------|
| `09_B0005_discharge_voltage.png` | B0005: Measured Discharge Voltage | Early, middle, and late discharge voltage curves |
| `10_B0006_discharge_voltage.png` | B0006: Measured Discharge Voltage | Early, middle, and late discharge voltage curves |
| `11_B0007_discharge_voltage.png` | B0007: Measured Discharge Voltage | Early, middle, and late discharge voltage curves |
| `12_B0018_discharge_voltage.png` | B0018: Measured Discharge Voltage | Early, middle, and late discharge voltage curves |

## Results (`results/`)

| File | Description |
|------|-------------|
| `battery_degradation_summary.csv` | Per-battery summary: initial/final capacity, SoH, capacity loss |
| `discharge_degradation_data.csv` | Full cycle-level discharge data with SoH and capacity fade |
| `impedance_data.csv` | Per-cycle Re and Rct values from impedance measurements |
| `fleet_telemetry.parquet` | PySpark-aggregated fleet telemetry with average SoH and max capacity |
| `battery_curves.h5` | HDF5 storage of battery voltage/capacity curves |
| `capacity_fade.csv` | Detailed capacity fade records |
| `soh_predictions.csv` | State of Health calculations per cycle |
| `voltage_divergence.csv` | Voltage divergence matrix data |
| `battery_cycles.csv` | Raw battery cycle records |
| `fleet_summary/` | PySpark fleet summary intermediate data |

## How to Regenerate

Run the notebook from the project root:

```bash
jupyter notebook codes/battery_bms.ipynb
```

Or execute the analysis script:

```bash
python codes/battery_bms.py
```

All outputs are saved to `outputs/graphs/` and `outputs/results/`.
