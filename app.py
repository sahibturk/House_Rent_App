"""
Streamlit web app for House Rent Prediction.

There are two modes:

1. Price Prediction (features → price)
   - User enters:
     - Area in square feet
     - Location score (1 to 10)
     - Furnished status (0 = Not furnished, 1 = Furnished)
   - The app predicts the monthly rent price (in INR) using the trained model.

2. Reverse Search (price → possible features)
   - User enters:
     - Monthly budget (price)
     - Tolerance around that budget
   - The app searches over a grid of (area, location score, furnished)
     and returns combinations whose predicted price is close to that budget.

I am using the RandomForestRegressor model trained in train_model.py.
"""

import numpy as np
import pandas as pd
import joblib
import streamlit as st

# -----------------------------
# Load the trained model once
# -----------------------------


@st.cache_resource
def load_model():
    """
    This function loads the trained RandomForest model from the .pkl file.
    I use st.cache_resource so the model is loaded only once and reused,
    which makes the Streamlit app faster.
    """
    model = joblib.load("house_rent_rf_model.pkl")
    return model


model = load_model()

# -----------------------------
# Reverse search helper
# -----------------------------


def reverse_search(target_price, tolerance=5000, max_results=50):
    """
    Given a target price and a tolerance range, this function searches for
    possible combinations of:
        - Area (in square feet)
        - Location score (1 to 10)
        - Furnished status (0 or 1)
    that produce a predicted price close to the given target.

    It returns a DataFrame of matching combinations,
    sorted by how close the predicted price is to the target.
    """

    # I define reasonable search ranges for each feature
    areas = np.arange(400, 2501, 100)  # 400, 500, 600, ..., 2500
    location_scores = np.arange(1, 11)  # 1 to 10
    furnished_values = [0, 1]  # 0 = Not furnished, 1 = Furnished

    rows = []

    # I loop through all possible combinations in this grid
    for area in areas:
        for loc in location_scores:
            for furn in furnished_values:
                # Prepare the input row in the same format as training
                x = np.array([[area, loc, furn]])

                # Predict the rent for this combination
                predicted_price = model.predict(x)[0]

                # Check if the predicted price is within the desired range
                if abs(predicted_price - target_price) <= tolerance:
                    rows.append(
                        {
                            "Area_sqft": area,
                            "LocationScore_1to10": loc,
                            "Furnished_0or1": furn,
                            "PredictedPrice_INR": round(predicted_price),
                            "Price_Difference": abs(predicted_price - target_price),
                        }
                    )

    # If no combinations are found, return an empty DataFrame with the right columns
    if not rows:
        return pd.DataFrame(
            columns=[
                "Area_sqft",
                "LocationScore_1to10",
                "Furnished_0or1",
                "PredictedPrice_INR",
                "Price_Difference",
            ]
        )

    # Otherwise, return all matches as a DataFrame sorted by closeness to target
    df = pd.DataFrame(rows)
    df = df.sort_values(by="Price_Difference")

    # I only keep the top 'max_results' rows to avoid a very long table
    return df.head(max_results)


# -----------------------------
# Streamlit UI layout
# -----------------------------

st.title("🏡 House Rent Prediction App")

st.markdown(
    """
This app uses a machine learning model to work with house rent prices.

**Mode 1: Price Prediction (features → price)**  
I predict the rent using:
- Area (square feet)  
- Location score (1 to 10)  
- Furnished status (0 or 1)  

**Mode 2: Reverse Search (price → options)**  
You tell me your budget, and I show possible combinations of:
- Area  
- Location score  
- Furnished / not furnished  
that match that budget approximately.
"""
)

# Let the user choose which mode they want to use
mode = st.radio(
    "Select mode:",
    ["Price Prediction (features → price)", "Reverse Search (price → options)"],
)

# -----------------------------
# Mode 1: Forward prediction
# -----------------------------

if mode == "Price Prediction (features → price)":
    st.subheader("Price Prediction")

    # Input: Area in square feet
    area_input = st.number_input(
        label="Area (in square feet)",
        min_value=400,
        max_value=2500,
        value=1200,
        step=50,
        help="Enter the carpet area of the house.",
    )

    # Input: Location score between 1 and 10
    location_input = st.slider(
        label="Location score (1 to 10)",
        min_value=1,
        max_value=10,
        value=5,
        help="Higher value means a better location.",
    )

    # Input: Furnished or not
    furnished_choice = st.radio(
        label="Furnished?",
        options=["Not furnished (0)", "Furnished (1)"],
        help="Select whether the house is furnished or not.",
    )
    furnished_value = 1 if "Furnished" in furnished_choice else 0

    # Predict button
    if st.button("Predict rent"):
        # Prepare the single input row in the same order as training
        input_features = np.array([[area_input, location_input, furnished_value]])

        # Use the trained model to predict the price
        predicted_rent = model.predict(input_features)[0]

        # Show result
        st.success(f"Estimated monthly rent: ₹ {round(predicted_rent):,}")

        # Also show what input the model saw (for clarity)
        st.info(
            f"Used features → Area: {area_input} sqft, "
            f"Location score: {location_input}, "
            f"Furnished: {furnished_value}"
        )

# -----------------------------
# Mode 2: Reverse search
# -----------------------------

else:
    st.subheader("Reverse Search (Budget → Possible Houses)")

    # Input: user budget (target rent)
    target_budget = st.number_input(
        label="Your monthly budget (₹)",
        min_value=5000,
        max_value=200000,
        value=50000,
        step=1000,
        help="Enter the monthly rent you can afford.",
    )

    # Input: tolerance around the budget
    tolerance_value = st.number_input(
        label="Tolerance (±₹ around your budget)",
        min_value=1000,
        max_value=30000,
        value=5000,
        step=1000,
        help="I will look for houses whose predicted rent is within this range.",
    )

    # Input: how many results to show
    max_results = st.slider(
        label="Maximum number of options to show",
        min_value=5,
        max_value=100,
        value=20,
        step=5,
        help="This limits how many rows I display in the table.",
    )

    st.markdown(
        f"""
For example, if your budget is **₹ {target_budget:,}** and tolerance is **₹ {tolerance_value:,}**,  
I will search for houses with predicted rent between  
**₹ {target_budget - tolerance_value:,} and ₹ {target_budget + tolerance_value:,}**.
"""
    )

    # Start the reverse search when the user clicks the button
    if st.button("Find possible options"):
        with st.spinner("Searching for matching combinations..."):
            results_df = reverse_search(
                target_price=target_budget,
                tolerance=tolerance_value,
                max_results=max_results,
            )

        # If nothing found:
        if results_df.empty:
            st.warning(
                "No matching combinations were found for this budget and tolerance."
            )
        else:
            st.success(f"Found {len(results_df)} possible combinations.")
            # Drop the helper 'Price_Difference' column from display but keep it in case needed
            display_df = results_df.drop(columns=["Price_Difference"])
            st.dataframe(display_df)
