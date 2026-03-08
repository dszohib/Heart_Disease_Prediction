# preprocess.py
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler

def load_data(train_path, test_path):
    train = pd.read_csv(train_path)
    test = pd.read_csv(test_path)
    return train, test

def preprocess(df, scaler=None, fit_scaler=True):
    df = df.copy()
    
    # Encode categorical variables
    cat_cols = ['Sex', 'Chest pain type', 'FBS over 120', 'EKG results', 'Exercise angina', 'Slope of ST', 'Thallium']
    for col in cat_cols:
        if df[col].dtype == 'object':
            df[col] = LabelEncoder().fit_transform(df[col])
    
    # Scale numerical columns
    num_cols = ['Age', 'BP', 'Cholesterol', 'Max HR', 'ST depression', 'Number of vessels fluro']
    if scaler is None:
        scaler = StandardScaler()
    if fit_scaler:
        df[num_cols] = scaler.fit_transform(df[num_cols])
    else:
        df[num_cols] = scaler.transform(df[num_cols])
    
    return df, scaler