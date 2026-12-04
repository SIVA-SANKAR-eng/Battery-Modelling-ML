
import pandas as pd
import numpy as np
import joblib
import os

from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# -----------------------------------
# 1. FILE PATHS
# -----------------------------------

base_path = r"C:\Users\hp\TransformerHealthDetection\TransformerHealthDetection"

file_path = os.path.join(base_path, "battery_dataset.csv")
results_path = os.path.join(base_path, "validation_results.csv")

model_path = os.path.join(base_path, "battery_nn_model.pkl")
scaler_path = os.path.join(base_path, "battery_scaler.pkl")

# -----------------------------------
# 2. LOAD DATASET
# -----------------------------------

data = pd.read_csv(file_path)

print("Dataset loaded successfully!")
print("Total samples:", len(data))

# -----------------------------------
# 3. INPUT FEATURES AND TARGET
# -----------------------------------

features = ['Current', 'SOC', 'RC1', 'RC2', 'RC3']

X = data[features]
y = data['Voltage']

# -----------------------------------
# 4. SEPARATE TRAINING AND TEST CURRENTS
# -----------------------------------

test_currents = [1.25, 2.25, 3.5]

train_data = data[~data['Current'].isin(test_currents)]
test_data = data[data['Current'].isin(test_currents)]

if test_data.empty:
    raise ValueError("No test data found. Check test_currents.")

X_train = train_data[features]
y_train = train_data['Voltage']

X_test = test_data[features]
y_test = test_data['Voltage']

print("\nTRAINING CURRENTS:")
print(sorted(train_data['Current'].unique()))

print("\nTEST CURRENTS:")
print(sorted(test_data['Current'].unique()))

# -----------------------------------
# 5. FEATURE SCALING
# -----------------------------------

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# -----------------------------------
# 6. BUILD NEURAL NETWORK
# -----------------------------------

model = MLPRegressor(
    hidden_layer_sizes=(64, 32),
    activation='relu',
    solver='adam',
    max_iter=2000,
    early_stopping=True,
    random_state=42
)

# -----------------------------------
# 7. TRAIN MODEL
# -----------------------------------

print("\nTraining neural network...")

model.fit(X_train_scaled, y_train)

print("Training completed!")

# -----------------------------------
# 8. SAVE TRAINED MODEL AND SCALER
# -----------------------------------

joblib.dump(model, model_path)
joblib.dump(scaler, scaler_path)

print("\nMODEL AND SCALER SAVED SUCCESSFULLY!")

print("Neural Network:", model_path)
print("Feature Scaler:", scaler_path)

# -----------------------------------
# 9. MAKE PREDICTIONS
# -----------------------------------

predictions = model.predict(X_test_scaled)

# -----------------------------------
# 10. MODEL EVALUATION
# -----------------------------------

mae = mean_absolute_error(y_test, predictions)
rmse = np.sqrt(mean_squared_error(y_test, predictions))
r2 = r2_score(y_test, predictions)

print("\nNEURAL NETWORK PERFORMANCE")

print("MAE:", mae, "V")
print("RMSE:", rmse, "V")
print("R2 Score:", r2)

# -----------------------------------
# 11. SAVE VALIDATION RESULTS
# -----------------------------------

results = test_data[['Time', 'Current', 'SOC']].copy()

results['Actual_Voltage'] = y_test.values
results['Predicted_Voltage'] = predictions

results.to_csv(results_path, index=False)

print("\nValidation results saved!")
print(results_path)

print("\nPredictions by test current:")

for current in test_currents:

    subset = results[results['Current'] == current]

    current_mae = mean_absolute_error(
        subset['Actual_Voltage'],
        subset['Predicted_Voltage']
    )

    print(f"{current} A - MAE: {current_mae:.6f} V")

print("\nALL OPERATIONS COMPLETED!")
