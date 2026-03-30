import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

def load_and_clean_data(filepath):
    # Load data
    df = pd.read_csv(filepath)
    
    # 1. Fix TotalCharges (Convert string spaces to NaN, then fill with median)
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    df['TotalCharges'] = df['TotalCharges'].fillna(df['TotalCharges'].median())
    
    # 2. Map Binary Columns to 1/0
    # Note: Using lowercase 'gender' to match the IBM dataset
    binary_cols = ['Partner', 'Dependents', 'PhoneService', 'PaperlessBilling', 'Churn']
    for col in binary_cols:
        df[col] = df[col].map({'Yes': 1, 'No': 0})
        
    # 3. Define Categorical Features for One-Hot Encoding
    cat_features = [
        'gender', 'MultipleLines', 'InternetService', 'OnlineSecurity', 
        'OnlineBackup', 'DeviceProtection', 'TechSupport', 
        'StreamingTV', 'StreamingMovies', 'Contract', 'PaymentMethod'
    ]
    
    # 4. Drop CustomerID and Encode
    df_final = pd.get_dummies(df.drop('customerID', axis=1), columns=cat_features, drop_first=True)
    
    return df_final

def prepare_split(df):
    X = df.drop('Churn', axis=1)
    y = df['Churn']
    # 80% Training, 20% Testing
    return train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)