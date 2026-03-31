import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def load_and_clean_data(filepath):
    """
    Load dataset and perform cleaning + encoding
    """
    # Load data
    df = pd.read_csv(filepath)

    # Drop customerID (no predictive value)
    if 'customerID' in df.columns:
        df.drop('customerID', axis=1, inplace=True)

    # Fix TotalCharges (convert to numeric)
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    df['TotalCharges'].fillna(df['TotalCharges'].median(), inplace=True)

    # Convert binary columns to 1/0
    binary_cols = ['Partner', 'Dependents', 'PhoneService', 'PaperlessBilling', 'Churn']
    for col in binary_cols:
        df[col] = df[col].map({'Yes': 1, 'No': 0})

    # Categorical columns for One-Hot Encoding
    cat_cols = [
        'gender', 'MultipleLines', 'InternetService', 'OnlineSecurity',
        'OnlineBackup', 'DeviceProtection', 'TechSupport',
        'StreamingTV', 'StreamingMovies', 'Contract', 'PaymentMethod'
    ]

    df = pd.get_dummies(df, columns=cat_cols, drop_first=True)

    # Feature Scaling (only numeric columns)
    scaler = StandardScaler()
    num_cols = ['tenure', 'MonthlyCharges', 'TotalCharges']
    df[num_cols] = scaler.fit_transform(df[num_cols])

    return df


def prepare_split(df):
    """
    Split dataset into train and test sets
    """
    X = df.drop('Churn', axis=1)
    y = df['Churn']

    return train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )