# Import necessary libraries
import pandas as pd
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier # Using RandomForest for optimization
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
import numpy as np
import shap # For explainability
import warnings

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')

print("Loading dataset...")
# Load the dataset
# Ensure the 'ny_hmda_2015.csv' file is in the same directory or provide the full path
try:
    df = pd.read_csv('ny_hmda_2015.csv')
    print(f"Dataset loaded successfully. Shape: {df.shape}")
except FileNotFoundError:
    print("Error: 'ny_hmda_2015.csv' not found. Please ensure the file is in the correct directory.")
    exit()

# --- Data Preprocessing and Feature Engineering ---

# Define all potential features, including sensitive attributes
all_features_raw = [
    'loan_amount_000s',          # Loan amount in thousands
    'applicant_income_000s',     # Applicant income in thousands
    'loan_type_name',            # Type of loan name (e.g., conventional, FHA)
    'property_type_name',        # Type of property name (e.g., 1-4 family, manufactured)
    'owner_occupancy_name',      # Owner occupancy status
    'hoepa_status_name',         # Home Ownership and Equity Protection Act status name
    'preapproval_name',          # Preapproval status name
    'msamd_name',                # Metropolitan Statistical Area/Micropolitan Statistical Area name
    'state_code',                # State code (all NY for this dataset)
    'county_code',               # County code
    'tract_to_msamd_income',     # Tract income as a percentage of MSA/MD income
    'number_of_owner_occupied_units', # Number of owner-occupied units in tract
    'number_of_1_to_4_family_units', # Number of 1-4 family units in tract
    'minority_population',       # Minority population in tract
    'population',                # Population in tract
    'hud_median_family_income',  # HUD median family income
    'applicant_race_name_1',     # Sensitive attribute
    'applicant_sex_name',        # Sensitive attribute
    'applicant_ethnicity_name'   # Sensitive attribute
]

target = 'action_taken_name' # Target variable: Loan approval/denial status

# Filter out rows where target is not a clear approval or denial
# 'Loan originated' is approval, 'Application denied by financial institution' is denial
df_filtered = df[df[target].isin(['Loan originated', 'Application denied by financial institution'])].copy()

# Create the binary target variable: 1 for approved, 0 for denied
df_filtered['loan_approved'] = (df_filtered[target] == 'Loan originated').astype(int)

# Filter all_features_raw to only include columns actually present in the DataFrame
existing_features_in_df = [f for f in all_features_raw if f in df_filtered.columns]
df_filtered = df_filtered[existing_features_in_df + ['loan_approved']].copy()

print("Handling missing values and performing feature engineering...")

# Define sensitive attributes
sensitive_attributes = ['applicant_race_name_1', 'applicant_sex_name', 'applicant_ethnicity_name']

# Define features for the model (excluding sensitive attributes)
model_features = [f for f in existing_features_in_df if f not in sensitive_attributes]

# Separate features (X_model) and sensitive attributes (X_sensitive)
X_model = df_filtered[model_features]
X_sensitive = df_filtered[sensitive_attributes]
y = df_filtered['loan_approved']

# Handle missing values for numerical features (simple imputation with median)
numerical_features = [
    'loan_amount_000s',
    'applicant_income_000s',
    'tract_to_msamd_income',
    'number_of_owner_occupied_units',
    'number_of_1_to_4_family_units',
    'minority_population',
    'population',
    'hud_median_family_income',
]
# Filter numerical_features to only include those present in X_model
numerical_features = [f for f in numerical_features if f in X_model.columns]

for col in numerical_features:
    X_model[col].fillna(X_model[col].median(), inplace=True)

# Handle missing values for categorical features (simple imputation with mode)
categorical_features = [
    'loan_type_name',
    'property_type_name',
    'owner_occupancy_name',
    'hoepa_status_name',
    'preapproval_name',
    'msamd_name',
    'state_code',
    'county_code'
]
# Filter categorical_features to only include those present in X_model
categorical_features = [f for f in categorical_features if f in X_model.columns]

for col in categorical_features:
    X_model[col].fillna(X_model[col].mode()[0], inplace=True)

# Handle missing values for sensitive attributes (mode imputation)
for col in sensitive_attributes:
    if col in X_sensitive.columns:
        X_sensitive[col].fillna(X_sensitive[col].mode()[0], inplace=True)

# --- Feature Engineering ---
# Create new features to potentially improve model performance

# 1. Loan Amount to Income Ratio
if 'loan_amount_000s' in X_model.columns and 'applicant_income_000s' in X_model.columns:
    X_model['loan_income_ratio'] = X_model['loan_amount_000s'] / (X_model['applicant_income_000s'] + 1e-6) # Add epsilon to avoid div by zero
    numerical_features.append('loan_income_ratio')
    print("Engineered 'loan_income_ratio'.")

# 2. Tract Income to HUD Median Income Ratio
if 'tract_to_msamd_income' in X_model.columns and 'hud_median_family_income' in X_model.columns:
    # tract_to_msamd_income is already a ratio, so we can use it directly or combine with HUD median
    # For simplicity, let's create a new feature that scales applicant income by HUD median
    if 'applicant_income_000s' in X_model.columns:
        X_model['applicant_income_hud_ratio'] = X_model['applicant_income_000s'] / (X_model['hud_median_family_income'] + 1e-6)
        numerical_features.append('applicant_income_hud_ratio')
        print("Engineered 'applicant_income_hud_ratio'.")

# 3. Tract Density (Population per 1-4 Family Units)
if 'population' in X_model.columns and 'number_of_1_to_4_family_units' in X_model.columns:
    X_model['tract_density'] = X_model['population'] / (X_model['number_of_1_to_4_family_units'] + 1e-6)
    numerical_features.append('tract_density')
    print("Engineered 'tract_density'.")


# Create a preprocessor using ColumnTransformer
preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numerical_features),
        ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features)
    ],
    remainder='drop' # Drop any other columns not specified (sensitive attributes are already separated)
)

print("Splitting data into training and testing sets...")
# Split data into training and testing sets, ensuring sensitive attributes are split consistently
X_model_train, X_model_test, X_sensitive_train, X_sensitive_test, y_train, y_test = train_test_split(
    X_model, X_sensitive, y, test_size=0.2, random_state=42, stratify=y
)

# --- Model Optimization (RandomForestClassifier with RandomizedSearchCV) ---
print("Building and optimizing RandomForestClassifier model with RandomizedSearchCV...")

# Define the model to be optimized
rf_classifier = RandomForestClassifier(random_state=42, n_jobs=-1)

# Define a parameter distribution for RandomizedSearchCV
# This is a smaller search space for demonstration, can be expanded for more thorough tuning
param_distributions = {
    'classifier__n_estimators': [100, 200, 300], # Number of trees in the forest
    'classifier__max_depth': [10, 20, None],     # Maximum depth of the tree (None means unlimited)
    'classifier__min_samples_split': [2, 5, 10], # Minimum number of samples required to split an internal node
    'classifier__min_samples_leaf': [1, 2, 4]    # Minimum number of samples required to be at a leaf node
}

# Create a pipeline that first preprocesses the data then applies the RandomForestClassifier model
optimized_model_pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', rf_classifier)
])

# Use RandomizedSearchCV for hyperparameter tuning
# n_iter controls the number of parameter settings that are sampled
random_search = RandomizedSearchCV(
    optimized_model_pipeline,
    param_distributions,
    n_iter=10, # Number of random combinations to try
    cv=3,      # 3-fold cross-validation
    verbose=2, # Verbosity level
    random_state=42,
    n_jobs=-1, # Use all available cores
    scoring='roc_auc' # Optimize for ROC AUC score
)

# Fit RandomizedSearchCV
random_search.fit(X_model_train, y_train)

best_model = random_search.best_estimator_
print(f"\nBest parameters found: {random_search.best_params_}")

print("Optimized model training complete. Making predictions...")
# Make predictions on the test set with the best model
y_pred_optimized = best_model.predict(X_model_test)
y_pred_proba_optimized = best_model.predict_proba(X_model_test)[:, 1]

# --- Record Performance Metrics for Optimized Model ---
print("\n--- Optimized Model Performance Metrics ---")
accuracy_optimized = accuracy_score(y_test, y_pred_optimized)
precision_optimized = precision_score(y_test, y_pred_optimized)
recall_optimized = recall_score(y_test, y_pred_optimized)
f1_optimized = f1_score(y_test, y_pred_optimized)
roc_auc_optimized = roc_auc_score(y_test, y_pred_proba_optimized)
conf_matrix_optimized = confusion_matrix(y_test, y_pred_optimized)

print(f"Accuracy (Optimized): {accuracy_optimized:.4f}")
print(f"Precision (Optimized): {precision_optimized:.4f}")
print(f"Recall (Optimized): {recall_optimized:.4f}")
print(f"F1-Score (Optimized): {f1_optimized:.4f}")
print(f"ROC AUC Score (Optimized): {roc_auc_optimized:.4f}")
print("\nConfusion Matrix (Optimized):")
print(conf_matrix_optimized)

# --- Basic Fairness Metric Calculation (Demographic Parity Difference) for Optimized Model ---
print("\n--- Basic Fairness Analysis (Demographic Parity Difference) for Optimized Model ---")

sensitive_attribute = 'applicant_race_name_1'

if sensitive_attribute in X_sensitive_test.columns:
    test_sensitive_data = X_sensitive_test[sensitive_attribute]

    # Define protected and unprotected groups
    protected_group_name = 'White'
    unprotected_group_name = 'Non-White'

    approval_rate_protected_optimized = np.mean(y_pred_optimized[test_sensitive_data == protected_group_name])
    approval_rate_unprotected_optimized = np.mean(y_pred_optimized[test_sensitive_data != protected_group_name])

    demographic_parity_difference_optimized = abs(approval_rate_protected_optimized - approval_rate_unprotected_optimized)

    print(f"Approval Rate ({protected_group_name}, Optimized): {approval_rate_protected_optimized:.4f}")
    print(f"Approval Rate ({unprotected_group_name}, Optimized): {approval_rate_unprotected_optimized:.4f}")
    print(f"Demographic Parity Difference (Absolute, Optimized): {demographic_parity_difference_optimized:.4f}")
    print("A value closer to 0 indicates better demographic parity.")
else:
    print(f"Sensitive attribute '{sensitive_attribute}' not found in the test data for fairness analysis.")


# --- Explainability with SHAP ---
print("\n--- Explainability Analysis with SHAP ---")

# SHAP requires the preprocessed data
X_model_test_processed = preprocessor.transform(X_model_test)

# Get feature names after one-hot encoding
feature_names = numerical_features + list(preprocessor.named_transformers_['cat'].get_feature_names_out(categorical_features))

# Create a DataFrame with processed test data and correct feature names
X_model_test_processed_df = pd.DataFrame(X_model_test_processed, columns=feature_names)

# Create a SHAP explainer for the best model's classifier (RandomForestClassifier)
explainer = shap.TreeExplainer(best_model.named_steps['classifier'])

# Calculate SHAP values for a subset of the test data for efficiency
# Using a smaller sample for SHAP calculation for faster execution in Canvas
sample_size = min(1000, X_model_test_processed_df.shape[0])
X_shap_sample = X_model_test_processed_df.sample(n=sample_size, random_state=42)
shap_values = explainer.shap_values(X_shap_sample)

# SHAP values for classification models return two arrays (for class 0 and class 1)
# We are interested in the SHAP values for the positive class (loan approved, which is class 1)
shap_values_class_1 = shap_values[1]

print("\nSHAP Global Feature Importance (Mean Absolute SHAP Value):")
# Calculate mean absolute SHAP values for global importance
mean_abs_shap_values = np.abs(shap_values_class_1).mean(axis=0)
global_importance_df = pd.DataFrame({
    'Feature': feature_names,
    'Mean_Abs_SHAP': mean_abs_shap_values
}).sort_values(by='Mean_Abs_SHAP', ascending=False)
print(global_importance_df.head(10)) # Print top 10 most important features

print("\nSHAP Local Explanation Example (First Approved Loan in Test Set):")
# Find an instance of an approved loan in the test set for local explanation
approved_loan_index = y_test[y_test == 1].index[0]
approved_loan_data = X_model_test_processed_df.loc[approved_loan_index]
shap_values_approved_loan = explainer.shap_values(approved_loan_data)[1] # SHAP values for class 1

# Print the SHAP values for this instance
local_explanation_df_approved = pd.DataFrame({
    'Feature': feature_names,
    'SHAP_Value': shap_values_approved_loan
}).sort_values(by='SHAP_Value', ascending=False)
print(local_explanation_df_approved.head(10)) # Top 10 positive contributions

print("\nSHAP Local Explanation Example (First Denied Loan in Test Set):")
# Find an instance of a denied loan in the test set for local explanation
denied_loan_index = y_test[y_test == 0].index[0]
denied_loan_data = X_model_test_processed_df.loc[denied_loan_index]
shap_values_denied_loan = explainer.shap_values(denied_loan_data)[1] # SHAP values for class 1

# Print the SHAP values for this instance
local_explanation_df_denied = pd.DataFrame({
    'Feature': feature_names,
    'SHAP_Value': shap_values_denied_loan
}).sort_values(by='SHAP_Value', ascending=True) # Sort ascending for negative contributions
print(local_explanation_df_denied.head(10)) # Top 10 negative contributions

print("\nScript execution complete. Results are printed above.")
