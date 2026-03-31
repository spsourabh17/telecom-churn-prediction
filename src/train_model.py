import os
import sys
import joblib
from xgboost import XGBClassifier
from sklearn.metrics import classification_report, accuracy_score, roc_auc_score

# Allow import from src folder
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from preprocessing import load_and_clean_data, prepare_split

# Paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, 'data', 'raw', 'telco_churn.csv')
MODEL_DIR = os.path.join(BASE_DIR, 'models')
MODEL_PATH = os.path.join(MODEL_DIR, 'churn_model.pkl')
COLUMNS_PATH = os.path.join(MODEL_DIR, 'model_columns.pkl')


def train():
    # Create models directory if not exists
    os.makedirs(MODEL_DIR, exist_ok=True)

    print("🔹 Step 1: Loading and Preprocessing Data")
    if not os.path.exists(DATA_PATH):
        print(f"❌ Data file not found at: {DATA_PATH}")
        return

    df = load_and_clean_data(DATA_PATH)
    X_train, X_test, y_train, y_test = prepare_split(df)

    print("🔹 Step 2: Training XGBoost Model")
    model = XGBClassifier(
        n_estimators=150,
        learning_rate=0.1,
        max_depth=5,
        random_state=42,
        eval_metric='logloss'
    )

    model.fit(X_train, y_train)

    print("🔹 Step 3: Model Evaluation")
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    accuracy = accuracy_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_prob)

    print(f"\n✅ Accuracy: {accuracy:.4f}")
    print(f"✅ ROC-AUC Score: {roc_auc:.4f}")

    print("\n📊 Classification Report:")
    print(classification_report(y_test, y_pred))

    print("🔹 Step 4: Saving Model and Metadata")
    joblib.dump(model, MODEL_PATH)
    joblib.dump(X_train.columns.tolist(), COLUMNS_PATH)

    print("✅ Model saved successfully!")
    print("🎯 Training Complete!")


if __name__ == "__main__":
    train()