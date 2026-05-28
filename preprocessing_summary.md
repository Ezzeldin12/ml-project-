# Preprocessing Analysis of `project_ML_final.ipynb`

## 1. Target Variable
*   **Variable Name**: `Medical Condition`
*   **Type**: Categorical (Multi-class)
*   **Encoding**: Label Encoded (0-6)
    *   Arthritis: 0
    *   Asthma: 1
    *   Cancer: 2
    *   Diabetes: 3
    *   Healthy: 4
    *   Hypertension: 5
    *   Obesity: 6

## 2. Features (X)
The dataset includes the following features:
*   **Demographic**: `Age`, `Gender`
*   **Medical Metrics**: `Glucose`, `Blood Pressure`, `BMI`, `Oxygen Saturation`, `Cholesterol`, `Triglycerides`, `HbA1c`
*   **Lifestyle**: `Smoking`, `Alcohol`, `Physical Activity`, `Diet Score`, `Sleep Hours`
*   **History/Other**: `Family History`, `Stress Level`, `LengthOfStay`
*   **Derived Feature - Age Groups**: `Age_Group_Young`, `Age_Group_Adult`, `Age_Group_Middle_Age`, `Age_Group_Senior` (One-Hot Encoded)

## 3. Derived Features
Two new features were engineered:
1.  **Health_Risk_Index**:
    ```python
    Health_Risk_Index = BMI + (Cholesterol / 100) + (Glucose / 100) + Stress Level
    ```
2.  **Lifestyle_Score**:
    ```python
    Lifestyle_Score = Physical Activity + Diet Score - Smoking - Alcohol
    ```

## 4. Preprocessing Pipeline Steps
The notebook applies the following transformations in order:

### A. Feature Engineering
*   Creation of `Health_Risk_Index` and `Lifestyle_Score`.
*   Creation of `Age_Group` buckets (implied OneHotEncoding source).

### B. Encoding
*   **Label Encoding**: Applied to `Gender` and the target `Medical Condition`.
*   **One-Hot Encoding**: Applied to `Age_Group`.

### C. Scaling
*   **StandardScaler**: Applied to all numerical columns (`num_cols`).
    *   Columns: `Age`, `Glucose`, `Blood Pressure`, `BMI`, `Oxygen Saturation`, `LengthOfStay`, `Cholesterol`, `Triglycerides`, `HbA1c`, `Smoking`, `Alcohol`, `Physical Activity`, `Diet Score`, `Family History`, `Stress Level`, `Sleep Hours`, `Health_Risk_Index`, `Lifestyle_Score`.

### D. Missing Value Imputation
*   **Numerical Columns**: `KNNImputer(n_neighbors=5)` applied to `Age`, `Glucose`, `Blood Pressure`, `Health_Risk_Index` (and typically all numericals after scaling).
*   **Categorical Columns**: `SimpleImputer(strategy='most_frequent')` applied to `Gender`.

### E. Outlier Handling
*   **IQR Method**: Outliers removed using the Interquartile Range (IQR) method (1.5 * IQR).

### F. Imbalance Handling
*   **SMOTE**: usage indicated by section header "Handeling Imbalanced Data Using SMOTE".

## 5. Model Note
*   The saved model `model1.pkl` was found to be a raw model object, **not a pipeline**.
*   **Implication**: All the preprocessing steps listed above (Feature Engineering -> Encoding -> Scaling -> Imputation) must be manually replicated in any inference script or app before passing data to the model.
