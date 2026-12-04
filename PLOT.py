
import pandas as pd
import matplotlib.pyplot as plt

# Load validation results
data = pd.read_csv(
    r"C:\Users\hp\TransformerHealthDetection\TransformerHealthDetection\validation_results.csv"
)

# Plot predictions for each unseen current
for current in sorted(data['Current'].unique()):

    subset = data[data['Current'] == current]

    plt.figure(figsize=(9, 5))

    plt.plot(
        subset['SOC'],
        subset['Actual_Voltage'],
        label='Modelica Voltage',
        linewidth=2
    )

    plt.plot(
        subset['SOC'],
        subset['Predicted_Voltage'],
        label='Neural Network Prediction',
        linestyle='--',
        linewidth=2
    )

    plt.xlabel('State of Charge (SOC)')
    plt.ylabel('Terminal Voltage (V)')
    plt.title(f'Modelica vs Neural Network at {current} A')

    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    plt.savefig(f'comparison_{current}A.png', dpi=300)
    plt.show()

print("Comparison graphs generated successfully!")
