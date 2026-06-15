# ============================================
# CAR PRICE PREDICTION USING MACHINE LEARNING
# ============================================

# Import Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from sklearn.ensemble import RandomForestRegressor
import pickle

# --------------------------------------------
# LOAD DATA
# --------------------------------------------

df = pd.read_csv("car_data.csv")

print("\nDataset Loaded Successfully\n")

print(df.head())

# --------------------------------------------
# BASIC INFORMATION
# --------------------------------------------

print("\nDataset Shape:")
print(df.shape)

print("\nColumns:")
print(df.columns)

print("\nMissing Values:")
print(df.isnull().sum())

print("\nStatistics:")
print(df.describe())

# --------------------------------------------
# FEATURE ENGINEERING
# --------------------------------------------

CURRENT_YEAR = 2025

df["Car_Age"] = CURRENT_YEAR - df["Year"]

df.drop(
    columns=["Year"],
    inplace=True
)

# --------------------------------------------
# ENCODING CATEGORICAL DATA
# --------------------------------------------

encoder = LabelEncoder()

categorical = [
    "Car_Name",
    "Fuel_Type",
    "Selling_type",
    "Transmission"
]

for col in categorical:
    df[col] = encoder.fit_transform(df[col])

# --------------------------------------------
# SPLIT FEATURES & TARGET
# --------------------------------------------

X = df.drop(
    "Selling_Price",
    axis=1
)

y = df["Selling_Price"]

print("\nFeature Columns:")
print(X.columns)

# --------------------------------------------
# TRAIN TEST SPLIT
# --------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# --------------------------------------------
# MODEL TRAINING
# --------------------------------------------

model = RandomForestRegressor(
    n_estimators=300,
    random_state=42
)

model.fit(
    X_train,
    y_train
)

print("\nModel Training Completed")

# --------------------------------------------
# PREDICTION
# --------------------------------------------

pred = model.predict(X_test)

# --------------------------------------------
# MODEL EVALUATION
# --------------------------------------------

mae = mean_absolute_error(
    y_test,
    pred
)

mse = mean_squared_error(
    y_test,
    pred
)

rmse = np.sqrt(
    mse
)

r2 = r2_score(
    y_test,
    pred
)

print("\n===== RESULTS =====")

print("MAE :", round(mae, 3))
print("MSE :", round(mse, 3))
print("RMSE:", round(rmse, 3))
print("R2 Score:", round(r2, 3))

# --------------------------------------------
# FEATURE IMPORTANCE
# --------------------------------------------

importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": model.feature_importances_
})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

print("\nFeature Importance:")
print(importance)

# --------------------------------------------
# VISUALIZATION
# --------------------------------------------

plt.figure(figsize=(8,6))

plt.scatter(
    y_test,
    pred
)

plt.xlabel(
    "Actual Price"
)

plt.ylabel(
    "Predicted Price"
)

plt.title(
    "Actual vs Predicted Price"
)

plt.savefig(
    "actual_vs_predicted.png"
)

plt.show()

# --------------------------------------------
# SAVE MODEL
# --------------------------------------------

pickle.dump(
    model,
    open(
        "car_price_model.pkl",
        "wb"
    )
)

print("\nModel Saved Successfully")

# --------------------------------------------
# CUSTOM PREDICTION
# --------------------------------------------

sample = X.iloc[0:1]

prediction = model.predict(
    sample
)

print(
    "\nSample Predicted Price:",
    prediction[0]
)

print(
    "\nProject Completed Successfully"
)