# BNPL Financial Default Risk Prediction

## Project Overview
This project analyzes customer financial behavior and predicts Buy Now, Pay Later (BNPL) default risk levels (**Low**, **Medium**, and **High**) using machine learning classification models on a dataset of 10,000 customers.

## Dataset Overview
The dataset (`BNPL_Financial_Default_Risk_Dataset.csv`) contains 10,000 records and 11 features covering customer demographics, financial stability, and BNPL usage:
* **Demographics & Employment:** `Age`, `Employment_Status` (Employed, Student, Freelancer, Unemployed)
* **Financial Indicators:** `Income_USD`, `Credit_Score`, `Late_Payment_History`
* **BNPL Activity:** `Total_BNPL_Active_Loans`, `Total_BNPL_Debt_USD`, `Shopping_Category_Most_Frequent`, `Average_Transaction_Value_USD`
* **Target Variable:** `Default_Risk` (Low, Medium, High)

## Workflow & Methodology
1. **Exploratory Data Analysis (EDA):** Examined feature distributions, class balances, and relationships across employment status, credit scores, late payment history, and BNPL debt.
2. **Data Cleaning & Preprocessing:**
   * Filled missing values in `Income_USD` (mean) and `Credit_Score` (median).
   * Removed extreme outliers across numerical features using the Interquartile Range (`IQR`) method, leaving 9,000 clean records.
   * Encoded categorical features using `LabelEncoder` and standardized numerical features with `StandardScaler`.
3. **Model Training & Evaluation:** Split data into 80% training (7,200 rows) and 20% testing (1,800 rows) sets, then trained and evaluated **Logistic Regression** and **Random Forest Classifier** models.
4. **Model Saving:** Saved the trained model (`rf_model.pkl`) and scaler (`scaler.pkl`) using `joblib` for predicting risk on new customer profiles.

## Model Performance
| Model | Testing Accuracy | Highlights |
| :--- | :---: | :--- |
| **Logistic Regression** | **97.06%** | Strong overall accuracy and precision across risk levels |
| **Random Forest Classifier** | **93.67%** | Configured with balanced class weights (`max_depth=8`, `n_estimators=100`) to improve Medium/High risk recall |

## Key Insights
* **Debt & Active Loans:** `Total_BNPL_Active_Loans` and `Total_BNPL_Debt_USD` show a strong positive correlation (`0.89`).
* **Risk Distribution:** 88.0% of customers fall into the Low risk category, while 6.8% are Medium risk and 5.2% are High risk.
* **Repayment Behavior:** Customers with prior late payment histories and lower credit scores show higher default risk.

## Tech Stack
* **Language:** Python
* **Libraries:** `pandas`, `seaborn`, `matplotlib`, `scikit-learn`, `joblib`
