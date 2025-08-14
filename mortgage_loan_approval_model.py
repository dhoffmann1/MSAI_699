# Import necessary libraries
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
import numpy as np
import warnings

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')

print("Loading dataset...")
# Load the dataset
try:
    df = pd.read_csv('ny_hmda_2015.csv')
    print(f"Dataset loaded successfully. Shape: {df.shape}")
except FileNotFoundError:
    print("Error: 'ny_hmda_2015.csv' not found. Please ensure the file is in the correct directory.")
    exit()

# --- Data Preprocessing ---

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


print("Handling missing values and preparing data for pipeline...")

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
    if col in X_sensitive.columns: # Ensure the column exists in X_sensitive
        X_sensitive[col].fillna(X_sensitive[col].mode()[0], inplace=True)


# Create a preprocessor using ColumnTransformer
# This will apply StandardScaler to numerical features and OneHotEncoder to categorical features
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

# --- Baseline Model Implementation (Logistic Regression) ---
print("Building and training baseline Logistic Regression model...")

# Create a pipeline that first preprocesses the data then applies the Logistic Regression model
model_pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', LogisticRegression(solver='liblinear', random_state=42, n_jobs=-1))
])

# Train the model
model_pipeline.fit(X_model_train, y_train)

print("Model training complete. Making predictions...")
# Make predictions on the test set
y_pred = model_pipeline.predict(X_model_test)
y_pred_proba = model_pipeline.predict_proba(X_model_test)[:, 1]

# --- Record Performance Metrics ---
print("\n--- Model Performance Metrics ---")
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
roc_auc = roc_auc_score(y_test, y_pred_proba)
conf_matrix = confusion_matrix(y_test, y_pred)

print(f"Accuracy: {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall: {recall:.4f}")
print(f"F1-Score: {f1:.4f}")
print(f"ROC AUC Score: {roc_auc:.4f}")
print("\nConfusion Matrix:")
print(conf_matrix)

# --- Basic Fairness Metric Calculation (Demographic Parity Difference) ---
print("\n--- Basic Fairness Analysis (Demographic Parity Difference) ---")

sensitive_attribute = 'applicant_race_name_1'

if sensitive_attribute in X_sensitive_test.columns:
    test_sensitive_data = X_sensitive_test[sensitive_attribute]

    # Define protected and unprotected groups
    protected_group_name = 'White'
    unprotected_group_name = 'Non-White' # This will include all other races

    # Calculate approval rates for each group
    # Ensure to handle potential NaN values in sensitive attribute if not already imputed
    # Use .loc for explicit indexing to avoid SettingWithCopyWarning
    approval_rate_protected = np.mean(y_pred[test_sensitive_data == protected_group_name])
    approval_rate_unprotected = np.mean(y_pred[test_sensitive_data != protected_group_name])

    demographic_parity_difference = abs(approval_rate_protected - approval_rate_unprotected)

    print(f"Approval Rate ({protected_group_name}): {approval_rate_protected:.4f}")
    print(f"Approval Rate ({unprotected_group_name}): {approval_rate_unprotected:.4f}")
    print(f"Demographic Parity Difference (Absolute): {demographic_parity_difference:.4f}")
    print("A value closer to 0 indicates better demographic parity.")
else:
    print(f"Sensitive attribute '{sensitive_attribute}' not found in the test data for fairness analysis.")

print("\nScript execution complete.")
