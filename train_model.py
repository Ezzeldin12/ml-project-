
import pandas as pd
import numpy as np
import pickle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from imblearn.over_sampling import SMOTE

# 1. Load Data
df = pd.read_csv('dirty_v3_path.csv')


# Drop NaNs in Target
df = df.dropna(subset=['Medical Condition'])

# Drop Noise Columns
cols_to_drop = ['random_notes', 'noise_col']
df = df.drop(columns=[c for c in cols_to_drop if c in df.columns])

# Split X, y
X = df.drop('Medical Condition', axis=1)
y = df['Medical Condition']

# Train Test Split (Stratify=y, random_state=42)
x_train, x_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.1,
    random_state=42,
    stratify=y
)

# 2. Feature Engineering on x_train
# Suppress SettingWithCopyWarning
pd.options.mode.chained_assignment = None 

# Create Health_Risk_Index
x_train['Health_Risk_Index'] = (
    x_train['BMI'] +
    x_train['Cholesterol'] / 100 +
    x_train['Glucose'] / 100 +
    x_train['Stress Level']
)

# Create Lifestyle_Score
x_train['Lifestyle_Score'] = (
    x_train['Physical Activity'] +
    x_train['Diet Score'] -
    x_train['Smoking'] -
    x_train['Alcohol']
)

# Create Age_Group
x_train['Age_Group'] = pd.cut(
    x_train['Age'],
    bins=[0, 30, 45, 60, 100],
    labels=['Young', 'Adult', 'Middle_Age', 'Senior']
)

# 3. Categorical Processing
# Impute Gender
imputer_gender = SimpleImputer(strategy='most_frequent')
x_train['Gender'] = imputer_gender.fit_transform(x_train[['Gender']]).ravel()

# Label Encode Gender
le_gender = LabelEncoder()
x_train['Gender'] = le_gender.fit_transform(x_train['Gender'])

# One-Hot Encode Age_Group
# We need to ensure we catch all categories even if subset misses one (unlikely with 90% split but possible)
# pd.get_dummies dynamically creates cols.
x_train = pd.get_dummies(x_train, columns=['Age_Group'])

# Target Encoding
le_medical = LabelEncoder()
y_train = le_medical.fit_transform(y_train)


# 4. Numerical Processing
num_cols = [
    'Age', 'Glucose', 'Blood Pressure', 'BMI', 'Oxygen Saturation',
    'LengthOfStay', 'Cholesterol', 'Triglycerides', 'HbA1c', 'Smoking',
    'Alcohol', 'Physical Activity', 'Diet Score', 'Family History',
    'Stress Level', 'Sleep Hours', 'Health_Risk_Index', 'Lifestyle_Score'
]

print("Check dtypes before scaling:")
print(x_train[num_cols].dtypes)

# Check for non-numeric values
for col in num_cols:
    if x_train[col].dtype == 'object':
        print(f"Column {col} is object. Unique values: {x_train[col].unique()[:10]}")

# Create Scaler (StandardScaler)
# Fit on x_train[num_cols]. 
# Handling NaNs: Notebook says "We scaled ... before imputation".
# StandardScaler throws error on NaN in sklearn < 0.24 (usually). 
# But in Colab (newer sklearn), it might support it? 
# Or pandas handles it? 
# To be robust, we'll fill NaNs with mean PROVISIONALLY to fit scaler, 
# match the notebook logic as best as possible or assumes notebook used a version that tolerates it.
# Actually, let's use the 'partial_fit' trick or similar if needed, 
# BUT simpler: Calculate mean/std ignoring NaNs using pandas, set scaler params manually.
scaler = StandardScaler()
# Manual fit to handle NaNs safely and reproduce "Scale before Impute" logic
# which implies we want the scale of existing data.
mean = x_train[num_cols].mean()
std = x_train[num_cols].std()
scaler.mean_ = mean.values
scaler.scale_ = std.values
scaler.var_ = std.values ** 2
scaler.n_samples_seen_ = len(x_train)

# Transform
# We perform (x - u) / s. This preserves NaNs.
x_train[num_cols] = (x_train[num_cols] - mean) / std

# Imputation (Numerical)
# miss_col_num = ['Age', 'Glucose', 'Blood Pressure', 'Health_Risk_Index']
miss_col_num = ['Age', 'Glucose', 'Blood Pressure', 'Health_Risk_Index']
knn_imputer = KNNImputer(n_neighbors=5)

# Fit on scaled data (as per notebook)
# Fit only on the missing columns? Notebook: x_train[miss_col_num] = imputer.fit_transform(...)
# This implies the imputer *only sees* 4 columns.
knn_imputer.fit(x_train[miss_col_num])
x_train[miss_col_num] = knn_imputer.transform(x_train[miss_col_num])

# Finalize Columns
# x_train currently has all columns properly processed.
# We need to handle potential missing dummy columns (if test set has them but train didn't? Unlikely here).
# We should save the columns list.
final_cols = x_train.columns.tolist()

# 5. SMOTE
smote = SMOTE(random_state=42)
x_train_res, y_train_res = smote.fit_resample(x_train, y_train)

# 6. Model Training
# Logistic Regression
log_model = LogisticRegression(max_iter=1000)

# Random Forest
best_rf = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
    n_jobs=-1
)

# Gradient Boosting
gb_model = GradientBoostingClassifier(random_state=42)

# Ensemble
ensemble_model = VotingClassifier(
    estimators=[
        ('lr', log_model),
        ('rf', best_rf),
        ('gb', gb_model)
    ],
    voting='hard'
)

print("Training Ensemble Model...")
ensemble_model.fit(x_train_res, y_train_res)
print("Training Complete.")

# 7. Save Resources
preprocessors = {
    'scaler': scaler,
    'imputer_gender': imputer_gender,
    'le_gender': le_gender,
    'le_medical': le_medical,
    'knn_imputer': knn_imputer,
    'num_cols': num_cols,
    'miss_col_num': miss_col_num,
    'final_feature_names': final_cols,
    'age_group_categories': ['Young', 'Adult', 'Middle_Age', 'Senior']
}

with open('preprocessors.pkl', 'wb') as f:
    pickle.dump(preprocessors, f)

with open('model1.pkl', 'wb') as f:
    pickle.dump(ensemble_model, f)

print("Saved model1.pkl and preprocessors.pkl")
