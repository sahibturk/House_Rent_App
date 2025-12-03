# 🏡 House Rent Prediction System

*A Machine Learning based two-way rental price prediction app*

---

## 📌 **Project Overview**

This project predicts **house rent prices** using Machine Learning.
It supports **two modes**:

### **1️⃣ Price Prediction Mode (Features → Price)**

User provides:

* Area (sqft)
* Location Score (1–10)
* Furnished (0/1)

The trained ML model predicts the **expected monthly rent (INR)**.

### **2️⃣ Reverse Search Mode (Price → Features)**

User provides:

* Their monthly budget
* Tolerance range

The system returns **possible house configurations** such as:

* Area range
* Location score
* Furnished/Unfurnished options
  …that match the user's budget based on the ML model’s predictions.

---

## 🚀 **Features**

* 🔹 Machine Learning model trained on 800+ synthetic rental records
* 🔹 RandomForestRegressor for accurate non-linear predictions
* 🔹 Two-way prediction:

  * *Forward*: price estimation
  * *Reverse*: budget-based house options
* 🔹 User-friendly Streamlit interface
* 🔹 Model evaluation: R², MAE, RMSE
* 🔹 Clean, modular Python code
* 🔹 Easy to extend with XGBoost/LightGBM later

---

## 📁 **Project Structure**

```
HouseRentApp/
│
├── house_rent_synthetic.csv         # Dataset (800+ rows)
├── train_model.py                   # Model training script
├── house_rent_rf_model.pkl          # Saved trained model
├── app.py                           # Streamlit web application
├── check_model.py                   # Model evaluation script
└── requirements.txt                 # Python dependencies
```

---

## 📊 **Dataset Description**

The dataset contains the following features:

| Column Name         | Description                                 |
| ------------------- | ------------------------------------------- |
| Area_sqft           | Size of the house in square feet (400–2500) |
| LocationScore_1to10 | Location quality on a scale of 1–10         |
| Furnished_0or1      | 0 = Unfurnished, 1 = Furnished              |
| Price_INR           | Monthly rental price (target variable)      |

Dataset is synthetic but modeled on realistic rental behavior.

---

## 🧠 **Machine Learning Model**

* Algorithm: **RandomForestRegressor (200 trees)**
* Reason:

  * Handles non-linear patterns
  * Works well on tabular data
  * More robust than SVR/Linear Regression
* Metrics Achieved:

  * **R² Score:** ~0.89
  * **MAE:** ~3000 INR
  * **RMSE:** ~4300 INR

These metrics indicate strong predictive performance.

---

## 🛠️ **How to Run the Project**

### **1. Install Dependencies**

```
pip install -r requirements.txt
```

### **2. Train the Model**

```
python train_model.py
```

This will generate:

```
house_rent_rf_model.pkl
```

### **3. Launch the Streamlit App**

```
streamlit run app.py
```

Your app will open at:

```
http://localhost:8501
```

---

## 🎮 **How the App Works**

### 🔷 **Mode 1: Price Prediction**

User inputs:

* Area
* Location score
* Furnished/unfurnished

App outputs:

```
Estimated rent in INR
```

---

### 🔷 **Mode 2: Reverse Search**

User inputs:

* Monthly budget
* ± tolerance
* Max number of results

App returns:

```
Possible (Area, LocationScore, Furnished) combinations 
that match your budget.
```

This mode works like a **budget recommender engine**.

---

## 📈 **Model Evaluation**

To validate accuracy:

```
python check_model.py
```

This displays:

* R² score
* MAE
* RMSE
* Sample rows comparing actual vs predicted values

---

## 🔧 **Technologies Used**

* **Python**
* **Pandas**
* **NumPy**
* **Scikit-learn**
* **Streamlit**
* **Joblib**

---

## 🔮 Future Improvements

* Integrate **XGBoost** / **LightGBM** for higher accuracy
* Add hyperparameter tuning (Optuna/RandomizedSearchCV)
* Deploy on Streamlit Cloud / Render
* Add feature importance charts
* Add real housing dataset

---

## 🙌 Author

Developed by: **[Mohd Sahib Raza]**
AIML Engineer / ML Developer
