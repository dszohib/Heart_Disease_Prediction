# train_model.py
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from xgboost import XGBClassifier
import joblib
from preprocess import preprocess  # your preprocessing functions

# --- 1. Load train dataset ---
train = pd.read_csv('data/train.csv')

# --- 2. Convert target to numeric ---
train['Heart Disease'] = train['Heart Disease'].map({'Absence': 0, 'Presence': 1})

# --- 3. Preprocess data ---
train, scaler = preprocess(train, fit_scaler=True)

# --- 4. Split features and target ---
X = train.drop(columns=['id', 'Heart Disease'])
y = train['Heart Disease']

# --- 5. Train-test split for validation ---
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

# --- 6. Train XGBoost Classifier ---
model = XGBClassifier(use_label_encoder=False, eval_metric='logloss')
model.fit(X_train, y_train)

# --- 7. Evaluate ---
y_pred = model.predict(X_val)
print("Validation Accuracy:", accuracy_score(y_val, y_pred))
print("Classification Report:\n", classification_report(y_val, y_pred))

# --- 8. Save model and scaler ---
joblib.dump(model, 'heart_disease_model.pkl')
joblib.dump(scaler, 'scaler.pkl')
print("✅ Model and scaler saved successfully!")