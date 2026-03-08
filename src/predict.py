# predict.py
import pandas as pd
import joblib
from preprocess import preprocess

# Load model and scaler
model = joblib.load('heart_disease_model.pkl')
scaler = joblib.load('scaler.pkl')

# Load test dataset
test = pd.read_csv('data/test.csv')

# Preprocess test features
test_processed, _ = preprocess(test, scaler=scaler, fit_scaler=False)
X_test = test_processed.drop(columns=['id'])

# Predict
predictions = model.predict(X_test)

# Save predictions
output = pd.DataFrame({'id': test['id'], 'Heart Disease Prediction': predictions})
output.to_csv('predictions.csv', index=False)
print("✅ Predictions saved to predictions.csv")