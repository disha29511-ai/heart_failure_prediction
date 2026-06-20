import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

RAW_VERSION = "1"
PROCESSED_VERSION = "1"
VERSION = f"{RAW_VERSION}.{PROCESSED_VERSION}"
"""
TODO
[ ] verify labels for Confusion Matrix
"""
def load_data(data_path):
    df_output_rf = pd.read_csv(data_path)
    print(f"Outputs from Random Forest successfully Loaded with Dimensions: {df_output_rf.shape}")
    y_test = df_output_rf.y_test
    y_test_pred = df_output_rf.y_pred
    y_test_proba = df_output_rf.y_proba
    return y_test, y_test_pred, y_test_proba

def get_confusion_matrix(y, y_pred, extracted_timestamp):
    """Display confusion matrix as a heatmap using seaborn.
    
    Args:
        y (pd.Series or np.ndarray): Actual target labels.
        y_pred (pd.Series or np.ndarray): Predicted target labels.
    """
    print("\nConfusion Matrix:")
    cm = confusion_matrix(y, y_pred)
    print(cm)
    
    # Plot confusion matrix as heatmap
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['No Heart Failure', 'Heart Failure'],
                yticklabels=['No Heart Failure', 'Heart Failure'],
                cbar_kws={'label': 'Count'})
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.title('Confusion Matrix')
    plt.tight_layout()
    plt.savefig(f"../data/outputs/{extracted_timestamp}_confusionmatrix.png")
    plt.show()

def get_metrics(y, y_pred):
    acc = accuracy_score(y, y_pred)
    tn, fp, fn, tp = confusion_matrix(y, y_pred).ravel()
    sensitivity = tp / (tp + fn) if (tp + fn) else 0.0
    specificity = tn / (tn + fp) if (tn + fp) else 0.0
    ppv = tp / (tp + fp) if (tp + fp) else 0.0

    if (tn + fn) != 0:
        npv = tn / (tn + fn)
    else:
        npv = 0.0

    print("Accuracy:", acc)
    print("Sensitivity (Recall):", sensitivity)
    print("Specificity:", specificity)
    print("Positive Predictive Value (PPV):", ppv)
    print("Negative Predictive Value (NPV):", npv)
    print()
    return acc, sensitivity, specificity, ppv, npv

def get_classification_report(y, y_pred):
    print("\nClassification Report:")
    print(classification_report(y, y_pred))


def save_model_comparison(model_id, acc, sensitivity, specificity, ppv, npv):
    comparison_path = Path(f"../results/model_comparison_v{RAW_VERSION}.{PROCESSED_VERSION}.csv")
    comparison_path.parent.mkdir(parents=True, exist_ok=True)

    row_df = pd.DataFrame([{
        "model_id": model_id,
        "accuracy": acc,
        "sensitivity": sensitivity,
        "specificity": specificity,
        "ppv": ppv,
        "npv": npv
    }])

    row_df.to_csv(
        comparison_path,
        mode="a",
        header=not comparison_path.exists(),
        index=False
    )
    print(f"Saved evaluation metrics to {comparison_path}")


def evaluate_model(model_name, model_output_path):
    y_test, y_test_pred, y_test_proba = load_data(model_output_path)
    extracted_timestamp = Path(model_output_path).stem.split("_")[0]
    model_id = f"{extracted_timestamp}_{model_name}.joblib"

    get_confusion_matrix(y_test, y_test_pred, extracted_timestamp)
    acc, sensitivity, specificity, ppv, npv = get_metrics(y_test, y_test_pred)
    get_classification_report(y_test, y_test_pred)
    save_model_comparison(model_id, acc, sensitivity, specificity, ppv, npv)


def main():
    evaluate_model(model_name='rf', model_output_path=f"../data/outputs/260620-192343_rf_output_v1.1.csv")
    evaluate_model(model_name='svc', model_output_path=f"../data/outputs/260620-192343_svc_output_v1.1.csv")


if __name__ == "__main__":
    main()