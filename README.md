# EV Battery BMS Analysis

## Overview
Analysis and monitoring of electric vehicle battery management system data using NASA Battery Data Set.

## Project Structure
```
EV_Battery_BMS_analysis/
├── README.md
├── codes/
│   ├── battery_bms.py          # Main Python analysis script
│   └── battery_bms.ipynb       # Jupyter notebook for interactive exploration
├── dataset/
│   └── Battery_DataSet/
│       ├── B0005.mat
│       ├── B0006.mat
│       ├── B0007.mat
│       ├── B0018.mat
│       └── ... other NASA dataset files
└── outputs/
    ├── plots/                   # Generated visualizations
    └── results/                 # Analysis outputs and reports
```

## Dataset
NASA Battery Data Set — MATLAB `.mat` files containing battery cycle data including:
- Voltage measurements
- Current measurements
- Temperature data
- Capacity information

## Requirements
The virtual environment is located at `/data/jupyter`:
```fish
source /data/jupyter/bin/activate.fish
```

## Usage
```fish
# Activate environment
source /data/jupyter/bin/activate.fish

# Run analysis
python codes/battery_bms.py

# Or open notebook
jupyter notebook codes/battery_bms.ipynb
```

## License
MIT
