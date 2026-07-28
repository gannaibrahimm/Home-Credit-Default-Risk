# Home Credit Default Risk Prediction

## Overview
An end-to-end machine learning pipeline to predict loan default risk using customer financial and credit data from the Home Credit Default Risk Kaggle competition (https://www.kaggle.com/c/home-credit-default-risk).

## Project Steps
1. Data Exploration - Loaded and explored the application_train dataset (307,511 rows, 122 columns), examined target class imbalance (~8% default rate) and missing data patterns.
2. Data Cleaning - Dropped columns with over 50% missing values, fixed a known anomaly in the DAYS_EMPLOYED column, and filled remaining missing values (median for numeric columns, mode for categorical columns).
3. Feature Engineering - Created new features including credit-to-income ratio, annuity-to-income ratio, age in years, employment length in years, and credit-to-goods-price ratio.
4. Model Training - Trained and compared Random Forest and LightGBM classifiers using AUC as the evaluation metric, given the class imbalance in the target variable.
5. Hyperparameter Tuning - Used RandomizedSearchCV with 3-fold cross-validation to tune LightGBM parameters (number of estimators, learning rate, max depth, number of leaves).
6. Model Interpretation - Used SHAP (SHapley Additive exPlanations) to identify the most influential features driving predictions, both globally across all customers and for individual predictions.

## Results
- Random Forest AUC: 0.7406
- LightGBM AUC: 0.7561
- Tuned LightGBM AUC: 0.7557

## Key Findings
The most influential features were EXT_SOURCE_2 and EXT_SOURCE_3 (external credit bureau scores), followed by loan-size-related features (credit-to-goods ratio, annuity, credit amount) and employment stability. This confirms the model is relying on legitimate credit-risk signals rather than noise.

## Tech Stack
Python, pandas, NumPy, scikit-learn, LightGBM, SHAP, matplotlib, seaborn

## How to Run
1. Clone this repository
2. Install dependencies: pip install pandas numpy scikit-learn lightgbm shap matplotlib seaborn jupyter
3. Download the dataset from Kaggle and place application_train.csv in the data/ folder
4. Run notebooks/01_data_exploration.ipynb