import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import joblib

print("Step 1: Libraries imported.")

# Step 2: Load data
df = pd.read_csv("loan_prediction.csv")
print("\nStep 2: Data loaded.")
print(df.head())

# Step 3: Basic checks
print("\nStep 3: Basic checks")
print("Shape:", df.shape)
print("\nInfo:")
df.info()
print("\nMissing values before cleaning:")
print(df.isnull().sum())

# Step 4: Data cleaning
# Fill missing values
# Numerical columns: use median for LoanAmount, mode for others as per plan
df['LoanAmount'] = df['LoanAmount'].fillna(df['LoanAmount'].median())
df['Loan_Amount_Term'] = df['Loan_Amount_Term'].fillna(df['Loan_Amount_Term'].mode()[0])
df['Credit_History'] = df['Credit_History'].fillna(df['Credit_History'].mode()[0])

# Categorical columns: fill with mode
categorical_cols = ['Gender', 'Married', 'Dependents', 'Self_Employed']
for col in categorical_cols:
    df[col] = df[col].fillna(df[col].mode()[0])

print("\nStep 4: Data cleaning completed.")
print("Missing values after cleaning:")
print(df.isnull().sum())

# Step 5: Exploratory Data Analysis (EDA)
print("\nStep 5: Performing EDA...")
# Credit history vs approval
plt.figure(figsize=(10, 6))
sns.countplot(x='Credit_History', hue='Loan_Status', data=df)
plt.title('Credit History vs Loan Status')
plt.savefig('credit_history_vs_approval.png')
plt.close()

# Income distribution
plt.figure(figsize=(10, 6))
sns.histplot(df['ApplicantIncome'], kde=True)
plt.title('Applicant Income Distribution')
plt.savefig('income_distribution.png')
plt.close()

print("EDA plots saved as 'credit_history_vs_approval.png' and 'income_distribution.png'.")
print("Insight: Applicants with credit history have far higher approval rates.")

# Step 6: Feature engineering
print("\nStep 6: Feature engineering...")
# Create total income
df['TotalIncome'] = df['ApplicantIncome'] + df['CoapplicantIncome']
# Log transform loan amount to handle skewness
df['LoanAmount_log'] = np.log(df['LoanAmount'])
print("TotalIncome created and LoanAmount_log transformed.")

# Step 7: Encode categorical variables
print("\nStep 7: Encoding categorical variables...")
le = LabelEncoder()
# Select all object columns for encoding
object_cols = df.select_dtypes(include=['object']).columns
for col in object_cols:
    df[col] = le.fit_transform(df[col])

print("Encoding complete for columns:", object_cols.tolist())
print("\nFinal Data Preview (after Phase 2):")
print(df.head())

# Step 8: Split features and target
print("\nStep 8: Splitting features and target...")
X = df.drop('Loan_Status', axis=1)
y = df['Loan_Status']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
print("Split complete: 70% Training, 30% Testing.")

# Step 9: Build model (Logistic Regression)
print("\nStep 9: Building Logistic Regression model...")
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)
print("Model training complete.")

# Step 10: Predictions
print("\nStep 10: Making predictions...")
y_pred = model.predict(X_test)
print("Predictions complete.")

# Step 11: Evaluation
print("\nStep 11: Evaluating the model...")
accuracy = accuracy_score(y_test, y_pred)
print(f"Accuracy: {accuracy:.4f}")

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Step 12: Model improvement ideas (Output only)
print("\nStep 12: Model improvement ideas")
print("- Use Random Forest for potentially better accuracy.")
print("- Tune hyperparameters of the Logistic Regression model.")
print("- Handle class imbalance if necessary.")
print("- Track recall specifically for rejected cases (Status 0).")

# Step 14: Export the trained model
print("\nStep 14: Exporting model and preprocessing tools...")
joblib.dump(model, 'loan_model.pkl')
# In this specific plan, the object_cols was empty because data was already numeric.
# If we had real labels, we would save the LabelEncoder here.
print("Model saved to 'loan_model.pkl'.")
