
import numpy as np
import pandas as pd
from fmpy import simulate_fmu
import os

# --------------------------------
# FILE PATHS
# --------------------------------

fmu_path = r"C:\Users\hp\AppData\Local\Temp\OpenModelica\OMEdit\arrangingbatteery.fmu"

save_path = r"C:\Users\hp\TransformerHealthDetection\TransformerHealthDetection\battery_dataset.csv"

# --------------------------------
# CURRENT CONDITIONS
# --------------------------------
currents = [
    0.5, 0.75, 1.0,
    1.125, 1.25, 1.375, 1.5,
    2.0, 2.125, 2.25, 2.375, 2.5,
    3.0, 3.25, 3.5, 3.75, 4.0
]

# --------------------------------
# DATA GENERATION
# --------------------------------

all_data = []

for current in currents:

    print(f"Simulating current: {current} A")

    input_data = np.array(
        [
            (0.0, current),
            (1800.0, current)
        ],
        dtype=[
            ('time', np.float64),
            ('CURRENTINPUT', np.float64)
        ]
    )

    result = simulate_fmu(
        fmu_path,
        start_time=0,
        stop_time=1800,
        input=input_data,
        output=[
            'SOCOUTPUT',
            'VOLAGEOUTPUT',
            'RC1RO',
            'RC2RO',
            'RC3RO'
        ]
    )

    df = pd.DataFrame({
        'Time': result['time'],
        'Current': current,
        'SOC': result['SOCOUTPUT'],
        'Voltage': result['VOLAGEOUTPUT'],
        'RC1': result['RC1RO'],
        'RC2': result['RC2RO'],
        'RC3': result['RC3RO']
    })

    all_data.append(df)

# --------------------------------
# COMBINE DATA
# --------------------------------

dataset = pd.concat(all_data, ignore_index=True)

# --------------------------------
# SAVE CSV
# --------------------------------

dataset.to_csv(save_path, index=False)

# --------------------------------
# DISPLAY RESULTS
# --------------------------------

print("\nDATASET GENERATED SUCCESSFULLY!")

print("Total samples:", len(dataset))

print("\nDataset columns:")
print(dataset.columns.tolist())

print("\nFirst five rows:")
print(dataset.head())

print("\nFinal SOC and voltage for each current:")

summary = dataset.groupby('Current').tail(1)

print(summary[['Current', 'SOC', 'Voltage']])

print("\nFile saved at:")
print(save_path)

print("File exists:", os.path.exists(save_path))
