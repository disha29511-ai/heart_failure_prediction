import os
import pandas as pd
import numpy as np
import joblib
from datetime import datetime
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from xgboost import XGBClassifier

"""
TODO:
[] add MLP
"""

RAW_VERSION = "1"
PROCESSED_VERSION = "1"

### Read preprocessed data
X_train = pd.read_csv(f"../data/processed/X_train_v{RAW_VERSION}.{PROCESSED_VERSION}.csv", index_col=0)
X_test = pd.read_csv(f"../data/processed/X_test_v{RAW_VERSION}.{PROCESSED_VERSION}.csv", index_col=0)
y_train = pd.read_csv(f"../data/processed/y_train_v{RAW_VERSION}.{PROCESSED_VERSION}.csv", index_col=0)
y_test = pd.read_csv(f"../data/processed/y_test_v{RAW_VERSION}.{PROCESSED_VERSION}.csv", index_col=0)

def get_timestamp():
    now = datetime.now()
    timestamp = now.strftime("%y%m%d-%H%M%S")
    return timestamp


def save_model_object(model, timestamp, model_name):
    """Save a trained model object to disk using joblib.

    Args:
        model: Trained model object.
        timestamp (str): Timestamp used in the filename.
        model_name (str): Short model identifier used for the filename.

    Returns:
        str: Path to the saved model file.
    """
    os.makedirs("../data/outputs/models", exist_ok=True)
    model_path = f"../data/outputs/models/{timestamp}_{model_name}.joblib"

    joblib.dump(model, model_path)
    return model_path


def train_lr(X_train, X_test, y_train, y_test, save_output=True, save_model=True, verbose=True):

    timestamp = get_timestamp()
    lr_model = LogisticRegression(random_state=42)

    # Train model
    lr_model.fit(X_train, y_train)

    # Predictions
    y_pred_test = lr_model.predict(X_test)

    # Class predictions
    y_pred_test = lr_model.predict(X_test)

    # Probability predictions
    y_test_proba = lr_model.predict_proba(X_test)

    # print(y_pred_test[:5])
    # print(y_test_proba[:5])

    output_df = pd.DataFrame({
        "y_test": y_test.squeeze(),
        "y_pred": y_pred_test,
        "y_proba": y_test_proba[:, 1]
    })

    if save_output:
        output_df.to_csv(f"../data/outputs/{timestamp}_lr_output_v{RAW_VERSION}.{PROCESSED_VERSION}.csv", index=False)

    if save_model:        
        model_path = save_model_object(lr_model, timestamp, "lr")
        if verbose:
            print(f"Logistic Regression model saved to {model_path}")

    return lr_model, output_df


def train_svm(X_train, X_test, y_train, y_test, kernel, save_output=True, save_model=True, verbose=True):
    """Train an SVM model and save predictions.

    Args:
        X_train (pd.DataFrame): Training feature data.
        X_test (pd.DataFrame): Test feature data.
        y_train (pd.Series or pd.DataFrame): Training target labels.
        y_test (pd.Series or pd.DataFrame): Test target labels.
        save_output (bool): Whether to save the prediction output to CSV. Defaults to True.
        save_model (bool): Whether to save the trained model to disk. Defaults to True.
        verbose (bool): Whether to print progress messages. Defaults to True.

    Returns:
        tuple: (svm_model, output_df)
    """
    timestamp = get_timestamp()
    svm_model = SVC(
        random_state=42,
        probability=True
        kernel = kernel
    )

    svm_model.fit(X_train, y_train)

    if verbose:
        print("SVM Training completed!")

    y_pred_test = svm_model.predict(X_test)
    y_test_proba = svm_model.predict_proba(X_test)

    if verbose:
        print("Predictions done!")

    output_df = pd.DataFrame({
        "y_test": y_test.squeeze(),
        "y_pred": y_pred_test,
        "y_proba": y_test_proba[:, 1]
    })
    if save_output:
        output_df.to_csv(f"../data/outputs/{timestamp}_svc_output_v{RAW_VERSION}.{PROCESSED_VERSION}.csv", index=False)

    if save_model:
        model_path = save_model_object(svm_model,timestamp, "svc")
        if verbose:
            print(f"SVM model saved to {model_path}")

    if verbose:
        print("svc_output.csv saved successfully!")

    return svm_model, output_df


def train_rf(X_train, X_test, y_train, y_test, save_output=True, save_model=True, verbose=True):
    timestamp = get_timestamp()
    rf_model = RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )

    rf_model.fit(X_train, y_train)

    if verbose:
        print("Random Forest training completed!")

    y_pred = rf_model.predict(X_test)
    y_test_proba = rf_model.predict_proba(X_test)

    output_df = pd.DataFrame({
        "y_test": y_test.squeeze(),
        "y_pred": y_pred,
        "y_proba": y_test_proba[:, 1]
    })

    if save_output:
        output_df.to_csv(f"../data/outputs/{timestamp}_rf_output_v{RAW_VERSION}.{PROCESSED_VERSION}.csv", index=False)
        if verbose:
            print("rf_output.csv saved successfully!")

    if save_model:
        model_path = save_model_object(rf_model,timestamp, "rf")
        if verbose:
            print(f"Random Forest model saved to {model_path}")

    return rf_model, output_df


def train_xgboost(X_train, X_test, y_train, y_test, save_output=True, save_model=True, verbose=True):
    timestamp = get_timestamp()
    xgb_model = XGBClassifier(
        n_estimators=100,
        max_depth=3,
        learning_rate=0.1,
        random_state=42
    )
    xgb_model.fit(X_train, y_train)

    if verbose:
        print("XGBoost training completed!")

    y_pred = xgb_model.predict(X_test)
    y_test_proba = xgb_model.predict_proba(X_test)

    output_df = pd.DataFrame({
        "y_test": y_test.squeeze(),
        "y_pred": y_pred,
        "y_proba": y_test_proba[:, 1]
    })

    if save_output:
        output_df.to_csv(f"../data/outputs/{timestamp}_xgb_output_v{RAW_VERSION}.{PROCESSED_VERSION}.csv", index=False)
        if verbose:
            print("xgb_output.csv saved successfully!")

    if save_model:
        model_path = save_model_object(xgb_model,timestamp, "xgb")
        if verbose:
            print(f"XGBoost model saved to {model_path}")

    return xgb_model, output_df


def main():
    """Train all models and save outputs and model objects."""
    train_lr(X_train, X_test, y_train, y_test, save_output=True, save_model=True, verbose=True)
    train_svm(X_train, X_test, y_train, y_test, kernel = "linear", save_output=True, save_model=True, verbose=True)
    train_rf(X_train, X_test, y_train, y_test, save_output=True, save_model=True, verbose=True)
    train_xgboost(X_train, X_test, y_train, y_test, save_output=True, save_model=True, verbose=True)

if __name__ == "__main__":
    main()