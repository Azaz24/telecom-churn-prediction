# Telecom Churn Prediction

## Overview

This project is a machine learning-based solution to predict whether a telecom customer is likely to churn (leave the service) or stay. The goal is to help telecom companies improve customer retention by identifying high-risk customers in advance.

The project follows a complete ML pipeline including data exploration, data cleaning, feature engineering, model training, and real-time prediction.

---

## Problem Statement

Customer churn is a major issue in the telecom industry. Losing customers impacts revenue and growth. This project aims to build a predictive model that classifies customers into:

- **Stay (0)**
- **Churn (1)**

---

## Dataset

The dataset contains telecom customer information such as:

- Customer demographics
- Subscription details
- Billing information
- Service usage
- Churn status (target variable)

---

## Project Workflow

### 1. Data Exploration (Task 1)
- Loaded dataset using Pandas
- Checked shape, data types, and missing values
- Identified duplicates and inconsistent data
- Explored target distribution (Churn)

---

### 2. Data Cleaning (Task 2)
- Removed duplicate records
- Dropped unnecessary columns (customerID)
- Handled missing values
- Standardized text data (case normalization, trimming spaces)
- Fixed typos and inconsistent categories
- Converted data types
- Handled outliers and invalid values

---

### 3. Model Training (Task 3)
- Encoded categorical variables using one-hot encoding
- Converted target variable (Yes → 1, No → 0)
- Split data into training and testing sets (80/20)
- Trained Logistic Regression model
- Evaluated model using:
  - Accuracy Score
  - Classification Report

---

### 4. Prediction System (Task 4)
- Built an interactive CLI-based prediction tool
- Took user input for customer details
- Used trained Logistic Regression model
- Predicted whether a customer will:
  - Stay
  - Churn

---

## Tech Stack

- Python
- Pandas
- NumPy
- Scikit-learn
- VS Code

---

## Project Structure
```
Telecom_Churn_Prediction/
│
├── churnguard_data.csv
├── task1_load_explore.py
├── task2_clean_data.py
├── task3_train_model.py
├── task4_predict.py
└── README.md
```


---

## Model Used

- Logistic Regression (Binary Classification)

---

## Example Prediction

```text
Enter tenure (months): 24  
Enter Monthly Charges: 65.50  
Enter Total Charges: 1500  
Senior Citizen? (1 = Yes, 0 = No): 0  
Contract type (0 = Month-to-month, 1 = One year, 2 = Two year): 1  

Prediction: This customer is likely to STAY.
```

---

## Conclusion

This project successfully demonstrates an end-to-end machine learning pipeline for telecom churn prediction, from raw data to a working prediction system.

✔ Status: Completed