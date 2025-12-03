"""
This script checks how good my trained house rent model is.

It does the following:
1. Loads the original dataset (house_rent_synthetic.csv)
2. Loads the trained model (house_rent_rf_model.pkl)
3. Predicts the price for all rows in the dataset
4. Calculates:
   - R2 score
   - Mean Absolute Error (MAE)
   - Root Mean Squared Error (RMSE)
5. Prints a few sample rows to compare:
   - True price
   - Predicted price
   - Difference
"""

import pandas as pd
import numpy as np
import joblib
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

# Step 1: Load the dataset
data = pd.read_csv("house_rent_synthetic.csv")

# Step 2: Define features (X) and target (y)
X = data[["Area_sqft", "LocationScore_1to10", "Furnished_0or1"]]
y_true = data["Price_INR"]

# Step 3: Load the trained model
model = joblib.load("house_rent_rf_model.pkl")

# Step 4: Predict prices for all rows
y_pred = model.predict(X)

# Step 5: Calculate evaluation metrics
r2 = r2_score(y_true, y_pred)
mae = mean_absolute_error(y_true, y_pred)
rmse = np.sqrt(mean_squared_error(y_true, y_pred))

print("=== Model Evaluation on Full Dataset ===")
print(f"R2 Score : {r2:.4f}")
print(f"MAE      : {mae:.2f} INR (average absolute error)")
print(f"RMSE     : {rmse:.2f} INR (penalizes large errors more)")
print()

# Step 6: Show a few random sample rows for manual inspection
print("=== Sample rows: Actual vs Predicted ===")
sample = data.sample(10, random_state=1).copy()
sample_features = sample[["Area_sqft", "LocationScore_1to10", "Furnished_0or1"]]
sample_pred = model.predict(sample_features)

sample["Predicted_Price_INR"] = np.round(sample_pred)
sample["Error_INR"] = sample["Predicted_Price_INR"] - sample["Price_INR"]

# Print selected columns nicely
print(
    sample[
        [
            "Area_sqft",
            "LocationScore_1to10",
            "Furnished_0or1",
            "Price_INR",
            "Predicted_Price_INR",
            "Error_INR",
        ]
    ]
    .sort_index()
    .to_string(index=False)
)
