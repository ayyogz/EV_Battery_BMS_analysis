
# EV Battery BMS Analysis

## Project Overview
This project analyzes lithium-ion battery performance using the NASA Battery Dataset. It demonstrates battery management system concepts, capacity degradation, State of Health (SoH), voltage divergence, internal resistance, thermal behavior, data storage, and machine learning.

## Project Structure

```text
EV_Battery_BMS_Analysis/
├── README.md
├── codes/
│   ├── battery_bms.py
│   └── battery_bms.ipynb
├── dataset/
│   └── Battery_DataSet/
│       ├── B0005.mat
│       ├── B0006.mat
│       ├── B0007.mat
│       └── B0018.mat
└── outputs/
    ├── graphs/
    ├── reports/
    └── results/
```

## Dataset
Source: NASA Lithium-Ion Battery Aging Dataset.

The project uses batteries B0005, B0006, B0007 and B0018. The MATLAB `.mat` files contain charge, discharge and impedance cycle measurements.

## Units Covered

1. **Object-Oriented Programming:** Battery Pack, Module, Cell and ChargeCycle classes; custom fault handling; capacity fade analysis.
2. **Statistical Analysis:** Capacity fade modelling, temperature and depth-of-discharge features, and SoH prediction.
3. **Numerical Computing:** Voltage divergence, rolling resistance analysis and electro-thermal heat estimation.
4. **Data Storage and Visualization:** HDF5 storage, equivalent-circuit calculations, degradation plots and thermal visualizations.
5. **Big Data and Deep Learning:** Parquet aggregation, data-audit module and optional GRU model implementations.

## Requirements

Install the commonly used packages:

```bash
pip install numpy scipy pandas matplotlib seaborn scikit-learn patsy statsmodels h5py numba pyarrow jupyter
```

PySpark, PyTorch and TensorFlow are optional and can be installed separately if required.

## Running the Project

From the project root:

```bash
python codes/battery_bms.py
```

Or open the notebook:

```bash
jupyter notebook codes/battery_bms.ipynb
```

