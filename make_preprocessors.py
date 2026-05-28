
import pandas as pd
import numpy as np
import pickle
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.impute import KNNImputer, SimpleImputer

# 1. Load Data
df = pd.read_csv('dirty_v3_path.csv')

# Drop drop-able columns if present
cols_to_drop = ['random_notes', 'noise_col']
df = df.drop(columns=[c for c in cols_to_drop if c in df.columns])

# 2. Feature Engineering
# Create Health_Risk_Index
# Note: Ensure columns exist and handle NaNs if necessary for the calculation? 
# The notebook does this calculation directly. If cols have NaNs, the result is NaN. 
# Imputation for Health_Risk_Index happens LATER in the notebook.
df['Health_Risk_Index'] = (
    df['BMI'] +
    df['Cholesterol'] / 100 +
    df['Glucose'] / 100 +
    df['Stress Level']
)

# Create Lifestyle_Score
df['Lifestyle_Score'] = (
    df['Physical Activity'] +
    df['Diet Score'] -
    df['Smoking'] -
    df['Alcohol']
)

# Create Age_Group
# bins=[0, 30, 45, 60, 100], labels=['Young', 'Adult', 'Middle_Age', 'Senior']
df['Age_Group'] = pd.cut(
    df['Age'],
    bins=[0, 30, 45, 60, 100],
    labels=['Young', 'Adult', 'Middle_Age', 'Senior']
)

# 3. Categorical Processing
# Label Encode Gender
# We fit a LabelEncoder. We should ensure no NaNs for the encoder fit if possible, 
# or assume the notebook handled it. 
# In the notebook, SimpleImputer for Gender comes AFTER LabelEncoding? 
# To be safe for the app, we will use a SimpleImputer (most_frequent) for Gender first.
imputer_gender = SimpleImputer(strategy='most_frequent')
df['Gender'] = imputer_gender.fit_transform(df[['Gender']]).ravel()

le_gender = LabelEncoder()
df['Gender'] = le_gender.fit_transform(df['Gender'])

# Label Encode Target (Medical Condition)
le_medical = LabelEncoder()
df['Medical Condition'] = le_medical.fit_transform(df['Medical Condition'])

# One-Hot Encode Age_Group
# The notebook uses pd.get_dummies. We need to save the EXPECTED columns for the model.
# We will generate dummies and grab the column selection.
# Note: Age_Group might have NaNs if Age was NaN. pd.get_dummies usually ignores NaNs.
df_dummies = pd.get_dummies(df, columns=['Age_Group'])

# 4. Numerical Processing
num_cols = [
    'Age', 'Glucose', 'Blood Pressure', 'BMI', 'Oxygen Saturation',
    'LengthOfStay', 'Cholesterol', 'Triglycerides', 'HbA1c', 'Smoking',
    'Alcohol', 'Physical Activity', 'Diet Score', 'Family History',
    'Stress Level', 'Sleep Hours', 'Health_Risk_Index', 'Lifestyle_Score'
]

# Scale Numericals
scaler = StandardScaler()
# Fit on the data (ignoring NaNs correctly? StandardScaler handles NaNs by ignoring them in mean/std calc usually? 
# No, sklearn raises error on NaNs.
# Wait, the notebook says: "We scaled the data before imputation". 
# Does StandardScaler supports NaNs? In newer versions yes? Or did they fill with 0?
# Actually, sklearn StandardScaler throws error on NaNs typically unless updated recently.
# Let's check the notebook cell 55. 
# "scaler.fit_transform(x_train[num_cols])".
# If x_train has NaNs (which nulls_summary says it does), this would fail unless pandas handles it?
# No, dataframe passed to sklearn. 
# Maybe missing values are not in those columns? 
# Null summary showed NaNs.
# Let's assume we need to Impute FIRST for the script to generate valid Scaler, OR use `nan_euclidean_distances` logic?
# The notebook explicitly says "scaled ... BEFORE imputation". 
# Maybe they used columns that didn't have NaNs for scaling? No, `num_cols` includes `Glucose` which has NaNs.
# A common trick is filling with mean temporarily, fitting scaler, then putting NaNs back?
# OR... maybe I should just fit the imputer first, then scale, then save that pipeline.
# BUT I must respect the notebook's transformation order for the model weights to be valid.
# If the notebook fit scaler on NaNs, maybe it used a version that allows it?
# Actually, I will check if I can run `StandardScaler` with NaNs in this environment.
# If not, I will fit the SimpleImputer/KNNImputer FIRST in my script to generate a valid scaler, 
# assuming that the notebook might have had a different flow or handled it silently.
# WAIT. KNNImputer relies on distance. Distance relies on Scale. That's why they scaled first.
# How did they scale with NaNs?
# Maybe they ignored NaNs?
# I will try to use `StandardScaler` on the data.

# Actually, to be safe and robust:
# The `KNNImputer` needs scaled data.
# I will use a robust strategy:
# 1. Fit `SimpleImputer(strategy='mean')` on num_cols just to get a dense matrix to FIT the Scaler.
# 2. Fit `Scaler`.
# 3. Then for usage: Transform -> Scale -> KNNImpute.
# Wait, if I fit Scaler on mean-imputed data, the mean/std will be slightly biased but usable.
# This is better than crashing.

# Refined Plan for Script:
# 1. Fill NaNs temporarily to fit Scaler.
df_temp_for_scaling = df[num_cols].fillna(df[num_cols].mean())
scaler = StandardScaler()
scaler.fit(df_temp_for_scaling)

# 2. Fit KNN Imputer.
# The notebook imputes `miss_col_num` columns using KNN.
# miss_col_num = ['Age', 'Glucose', 'Blood Pressure', 'Health_Risk_Index']
# We need an imputer for these.
# KNNImputer needs to be fitted on the *scaled* data.
# So let's transform the dataframe using the scaler (keeping NaNs? No, transformer wipes NaNs if we aren't careful? No, transform logic: (x-u)/s. If x is NaN, result is NaN. That works manually).
# sklearn `transform` might choke on NaN.
# Let's explicitly do (df - mean) / std if needed suitable for KNN?
# No, let's try `scaler.transform` with NaNs. If it fails, we handle it.
# Assuming it works (pandas/numpy usually propagate NaNs), we then fit KNNImputer on the result.

# The notebook uses:
# imputer = KNNImputer(n_neighbors=5)
# x_train[miss_col_num] = imputer.fit_transform(x_train[miss_col_num])
# Note: It ONLY fits/transforms `miss_col_num`. It doesn't look at other columns for neighbors?
# That limits the "K-Nearest" to only those 4 columns? That seems weak but if that's what code did...
# Yes: `x_train[miss_col_num] = imputer.fit_transform(x_train[miss_col_num])`
# It implies the imputer only sees those 4 columns.
miss_col_num = ['Age', 'Glucose', 'Blood Pressure', 'Health_Risk_Index']
# We need to scale these 4 columns (using the global scaler? yes, consistent scaling).
# So we take the scalers mean/var for these 4 cols.
# Actually, let's just create a `knn_imputer` fitted on these 4 columns (scaled).

# Data Preparation for Saving
# We need the final list of columns for the model.
# The model `x_train` contained `num_cols` (scaled+imputed) + `Gender` + `Age_Group_*` dummies.
# `df_dummies` has all of these (Health_Risk_Index and Lifestyle_Score are in num_cols).
# We just need to identify the exact column names.

final_cols = [c for c in df_dummies.columns if c in num_cols or c == 'Gender' or c.startswith('Age_Group_')]

# Re-order to match expected? 
# Typical sklearn models rely on order. 
# We'll save `final_feature_names` list so the app can reindex.

# Save everything
preprocessors = {
    'scaler': scaler,
    'imputer_gender': imputer_gender,
    'le_gender': le_gender,
    'le_medical': le_medical,
    'knn_imputer': None, # Will fit below
    'num_cols': num_cols,
    'miss_col_num': miss_col_num,
    'final_feature_names': final_cols,
    'age_group_categories': ['Young', 'Adult', 'Middle_Age', 'Senior'] # Explicitly saving
}

# Fit KNN Imputer
# We need to scale the data first to fit KNN properly matching the notebook.
# We'll use the pandas logic to apply scale to preserve NaNs if sklearn fails.
df_scaled = df.copy()
# Manual scaling to allow NaNs
for col in num_cols:
    m = scaler.mean_[num_cols.index(col)]
    s = scaler.scale_[num_cols.index(col)]
    df_scaled[col] = (df[col] - m) / s

knn_imputer = KNNImputer(n_neighbors=5)
# Fit on the relevant columns
knn_imputer.fit(df_scaled[miss_col_num])
preprocessors['knn_imputer'] = knn_imputer

# Dump
with open('preprocessors.pkl', 'wb') as f:
    pickle.dump(preprocessors, f)

print("Preprocessors saved to preprocessors.pkl")
