import os
import sys
import joblib
from xgboost import XGBClassifier
from sklearn.metrics import classification_report, accuracy_score

# This block allows train_model.py to find preprocessing.py in the same folder
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from preprocessing import load_and_clean_data, prepare_split

# Define Paths relative to the project root
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, 'data', 'telcom_data.csv')
MODEL_DIR = os.path.join(BASE_DIR, 'models')
MODEL_PATH = os.path.join(MODEL_DIR, 'churn_model.pkl')

def train():
    # Ensure models directory exists
    if not os.path.exists(MODEL_DIR):
        os.makedirs(MODEL_DIR)

    print("--- Step 1: Loading and Cleaning Data ---")
    if not os.path.exists(DATA_PATH):
        print(f"Error: Data file not found at {DATA_PATH}")
        return

    df = load_and_clean_data(DATA_PATH)
    X_train, X_test, y_train, y_test = prepare_split(df)
    
    print("--- Step 2: Training XGBoost Model ---")
    # Using XGBoost as it's top-tier for tabular data like this
    model = XGBClassifier(
        n_estimators=100,
        learning_rate=0.1,
        max_depth=5,
        random_state=42,
        use_label_encoder=False,
        eval_metric='logloss'
    )
    model.fit(X_train, y_train)
    
    print("--- Step 3: Evaluation ---")
    y_pred = model.predict(X_test)
    print(f"Accuracy: {accuracy_score(y_test, y_pred):.2f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    
    print(f"--- Step 4: Saving Model to {MODEL_PATH} ---")
    joblib.dump(model, MODEL_PATH)
    # Save the column names so the App knows the order
    joblib.dump(X_train.columns.tolist(), os.path.join(MODEL_DIR, 'model_columns.pkl'))
    print("Training Complete!")

if __name__ == "__main__":
    train()