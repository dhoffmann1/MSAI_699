# Import necessary libraries
import pandas as pd
from sklearn.model_selection import train_test_split, RandomizedSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
import numpy as np
import shap
import warnings

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')

print("Loading dataset...")
try:
    df = pd.read_csv('ny_hmda_2015.csv')
    print(f"Dataset loaded successfully. Shape: {df.shape}")
except FileNotFoundError:
    print("Error: 'ny_hmda_2015.csv' not found. Please ensure the file is in the correct directory.")
    exit()

# --- Data Preprocessing and Feature Engineering ---

all_features_raw = [
    'loan_amount_000s',
    'applicant_income_000s',
    'loan_type_name',
    'property_type_name',
    'owner_occupancy_name',
    'hoepa_status_name',
    'preapproval_name',
    'msamd_name',
    'state_code',
    'county_code',
    'tract_to_msamd_income',
    'number_of_owner_occupied_units',
    'number_of_1_to_4_family_units',
    'minority_population',
    'population',
    'hud_median_family_income',
    'applicant_race_name_1',
    'applicant_sex_name',
    'applicant_ethnicity_name'
]

target = 'action_taken_name'

df_filtered = df[df[target].isin(['Loan originated', 'Application denied by financial institution'])].copy()
df_filtered['loan_approved'] = (df_filtered[target] == 'Loan originated').astype(int)

existing_features_in_df = [f for f in all_features_raw if f in df_filtered.columns]
df_filtered = df_filtered[existing_features_in_df + ['loan_approved']].copy()

sensitive_attributes = ['applicant_race_name_1', 'applicant_sex_name', 'applicant_ethnicity_name']
model_features = [f for f in existing_features_in_df if f not in sensitive_attributes]

X_model = df_filtered[model_features]
X_sensitive = df_filtered[sensitive_attributes]
y = df_filtered['loan_approved']

numerical_features = [
    'loan_amount_000s', 'applicant_income_000s', 'tract_to_msamd_income',
    'number_of_owner_occupied_units', 'number_of_1_to_4_family_units',
    'minority_population', 'population', 'hud_median_family_income',
]
numerical_features = [f for f in numerical_features if f in X_model.columns]

for col in numerical_features:
    X_model[col].fillna(X_model[col].median(), inplace=True)

categorical_features = [
    'loan_type_name', 'property_type_name', 'owner_occupancy_name',
    'hoepa_status_name', 'preapproval_name', 'msamd_name',
    'state_code', 'county_code'
]
categorical_features = [f for f in categorical_features if f in X_model.columns]

for col in categorical_features:
    X_model[col].fillna(X_model[col].mode()[0], inplace=True)

for col in sensitive_attributes:
    if col in X_sensitive.columns:
        X_sensitive[col].fillna(X_sensitive[col].mode()[0], inplace=True)

# --- Feature Engineering ---
print("Performing feature engineering...")
if 'loan_amount_000s' in X_model.columns and 'applicant_income_000s' in X_model.columns:
    X_model['loan_income_ratio'] = X_model['loan_amount_000s'] / (X_model['applicant_income_000s'] + 1e-6)
    numerical_features.append('loan_income_ratio')
    print("Engineered 'loan_income_ratio'.")

if 'applicant_income_000s' in X_model.columns and 'hud_median_family_income' in X_model.columns:
    X_model['applicant_income_hud_ratio'] = X_model['applicant_income_000s'] / (X_model['hud_median_family_income'] + 1e-6)
    numerical_features.append('applicant_income_hud_ratio')
    print("Engineered 'applicant_income_hud_ratio'.")

if 'population' in X_model.columns and 'number_of_1_to_4_family_units' in X_model.columns:
    X_model['tract_density'] = X_model['population'] / (X_model['number_of_1_to_4_family_units'] + 1e-6)
    numerical_features.append('tract_density')
    print("Engineered 'tract_density'.")

# Create preprocessor for model features
preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numerical_features),
        ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features)
    ],
    remainder='drop'
)

print("Splitting data for initial training and testing (for SHAP example later)...")
X_model_train_full, X_model_test_full, X_sensitive_train_full, X_sensitive_test_full, y_train_full, y_test_full = train_test_split(
    X_model, X_sensitive, y, test_size=0.2, random_state=42, stratify=y
)

# --- Model Optimization (RandomForestClassifier with RandomizedSearchCV - Re-running for best model) ---
print("Re-training and optimizing RandomForestClassifier with RandomizedSearchCV for consistency...")

rf_classifier = RandomForestClassifier(random_state=42, n_jobs=-1)
param_distributions = {
    'classifier__n_estimators': [100, 200, 300],
    'classifier__max_depth': [10, 20, None],
    'classifier__min_samples_split': [2, 5, 10],
    'classifier__min_samples_leaf': [1, 2, 4]
}

optimized_model_pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', rf_classifier)
])

random_search = RandomizedSearchCV(
    optimized_model_pipeline,
    param_distributions,
    n_iter=10,
    cv=3,
    verbose=0, # Reduced verbosity for cleaner output during CV
    random_state=42,
    n_jobs=-1,
    scoring='roc_auc'
)

random_search.fit(X_model_train_full, y_train_full)
best_model = random_search.best_estimator_
print(f"Best parameters found during optimization: {random_search.best_params_}")

# --- Cross-Validation for Robust Evaluation ---
print("\n--- Performing Stratified K-Fold Cross-Validation ---")
n_splits = 5 # Number of folds
skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

cv_metrics = {
    'accuracy': [],
    'precision': [],
    'recall': [],
    'f1': [],
    'roc_auc': [],
    'demographic_parity_difference': []
}

fold_num = 1
for train_index, test_index in skf.split(X_model, y):
    print(f"Processing Fold {fold_num}/{n_splits}...")
    X_train_fold, X_test_fold = X_model.iloc[train_index], X_model.iloc[test_index]
    y_train_fold, y_test_fold = y.iloc[train_index], y.iloc[test_index]
    X_sensitive_test_fold = X_sensitive.iloc[test_index] # Get sensitive attributes for this fold's test set

    # Fit the best model on this fold's training data
    best_model.fit(X_train_fold, y_train_fold)

    # Make predictions
    y_pred_fold = best_model.predict(X_test_fold)
    y_pred_proba_fold = best_model.predict_proba(X_test_fold)[:, 1]

    # Record metrics for the fold
    cv_metrics['accuracy'].append(accuracy_score(y_test_fold, y_pred_fold))
    cv_metrics['precision'].append(precision_score(y_test_fold, y_pred_fold))
    cv_metrics['recall'].append(recall_score(y_test_fold, y_pred_fold))
    cv_metrics['f1'].append(f1_score(y_test_fold, y_pred_fold))
    cv_metrics['roc_auc'].append(roc_auc_score(y_test_fold, y_pred_proba_fold))

    # Calculate Demographic Parity Difference for the fold
    sensitive_attribute = 'applicant_race_name_1'
    if sensitive_attribute in X_sensitive_test_fold.columns:
        test_sensitive_data_fold = X_sensitive_test_fold[sensitive_attribute]
        protected_group_name = 'White'
        # Ensure we filter based on actual values in the fold's sensitive data
        approval_rate_protected_fold = np.mean(y_pred_fold[test_sensitive_data_fold == protected_group_name])
        approval_rate_unprotected_fold = np.mean(y_pred_fold[test_sensitive_data_fold != protected_group_name])
        demographic_parity_difference_fold = abs(approval_rate_protected_fold - approval_rate_unprotected_fold)
        cv_metrics['demographic_parity_difference'].append(demographic_parity_difference_fold)
    else:
        cv_metrics['demographic_parity_difference'].append(np.nan) # Append NaN if column not found for some reason

    fold_num += 1

print("\n--- Cross-Validation Average Metrics ---")
for metric, values in cv_metrics.items():
    if not pd.isna(values).all(): # Only print if there are non-NaN values
        print(f"Average {metric.replace('_', ' ').title()}: {np.mean(values):.4f} (+/- {np.std(values):.4f})")
    else:
        print(f"Average {metric.replace('_', ' ').title()}: N/A (Sensitive attribute not found consistently)")


# --- Error Analysis ---
print("\n--- Error Analysis (on the full test set used for previous report) ---")

# Re-evaluate the best_model on the initial full test set for consistent error analysis
y_pred_final = best_model.predict(X_model_test_full)
y_true_final = y_test_full

# Identify False Positives (Predicted 1, Actual 0)
fp_indices = X_model_test_full[(y_pred_final == 1) & (y_true_final == 0)].index
fp_data = df_filtered.loc[fp_indices]

# Identify False Negatives (Predicted 0, Actual 1)
fn_indices = X_model_test_full[(y_pred_final == 0) & (y_true_final == 1)].index
fn_data = df_filtered.loc[fn_indices]

print(f"\nNumber of False Positives (Predicted Approved, Actual Denied): {len(fp_data)}")
print(f"Number of False Negatives (Predicted Denied, Actual Approved): {len(fn_data)}")

# Sample characteristics of False Positives
if not fp_data.empty:
    print("\nSample Characteristics of False Positives (Predicted Approved, Actual Denied):")
    print(fp_data[['loan_amount_000s', 'applicant_income_000s', 'applicant_race_name_1', 'action_taken_name']].head())
    print("\nCommon loan_type_name for FPs:", fp_data['loan_type_name'].mode()[0])
    print("Common property_type_name for FPs:", fp_data['property_type_name'].mode()[0])
    print("Avg Loan Amount for FPs:", fp_data['loan_amount_000s'].mean())
    print("Avg Applicant Income for FPs:", fp_data['applicant_income_000s'].mean())
else:
    print("\nNo False Positives found in the test set for detailed analysis.")

# Sample characteristics of False Negatives
if not fn_data.empty:
    print("\nSample Characteristics of False Negatives (Predicted Denied, Actual Approved):")
    print(fn_data[['loan_amount_000s', 'applicant_income_000s', 'applicant_race_name_1', 'action_taken_name']].head())
    print("\nCommon loan_type_name for FNs:", fn_data['loan_type_name'].mode()[0])
    print("Common property_type_name for FNs:", fn_data['property_type_name'].mode()[0])
    print("Avg Loan Amount for FNs:", fn_data['loan_amount_000s'].mean())
    print("Avg Applicant Income for FNs:", fn_data['applicant_income_000s'].mean())
else:
    print("\nNo False Negatives found in the test set for detailed analysis.")


print("\nScript execution complete.")
