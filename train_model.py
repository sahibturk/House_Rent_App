"""
This script trains a house rent prediction model using three input features:
1. Area in square feet  (Area_sqft)
2. Location score (1 to 10)  (LocationScore_1to10)
3. Furnished status (0 = Not furnished, 1 = Furnished)  (Furnished_0or1)

Target variable:
- Monthly rent price in INR (Price_INR)

I am using RandomForestRegressor because:
- It can model non-linear relationships
- It usually does not give the same flat prediction for all inputs
- It automatically uses all three features together to decide the price
"""

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score
import joblib

# Step 1: Load the dataset from CSV
# Make sure this CSV file is in the same folder as this script
data = pd.read_csv("house_rent_synthetic.csv")

# Step 2: Define features (X) and target (y)
# These three columns are the inputs (what the user will provide)
X = data[["Area_sqft", "LocationScore_1to10", "Furnished_0or1"]]

# This is the rent price we want the model to learn and predict
y = data["Price_INR"]

# Step 3: Split the data into training and testing sets
# test_size=0.2 means 20% data for testing, 80% for training
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Step 4: Create the RandomForestRegressor model
# n_estimators = number of trees in the forest
model = RandomForestRegressor(
    n_estimators=200, random_state=42, n_jobs=-1  # use all CPU cores for speed
)

# Step 5: Train the model on the training data
model.fit(X_train, y_train)

# Step 6: Evaluate the model on the test data using R2 score
y_pred = model.predict(X_test)
score = r2_score(y_test, y_pred)
print(f"R2 Score on test data: {score:.4f}")

# Optional: Show a few example predictions vs actual values
print("\nSample predictions (first 5 rows of test set):")
sample_input = X_test.head()
sample_true = y_test.head()
sample_pred = model.predict(sample_input)

for i in range(len(sample_input)):
    print(
        f"Input -> Area: {sample_input.iloc[i]['Area_sqft']} sqft, "
        f"Location: {sample_input.iloc[i]['LocationScore_1to10']}, "
        f"Furnished: {sample_input.iloc[i]['Furnished_0or1']} "
        f"| True Price: {sample_true.iloc[i]} "
        f"| Predicted Price: {round(sample_pred[i])}"
    )

# Step 7: Save the trained model to a file so it can be used in the app
model_filename = "house_rent_rf_model.pkl"
joblib.dump(model, model_filename)
print(f"\nTrained model saved as: {model_filename}")
