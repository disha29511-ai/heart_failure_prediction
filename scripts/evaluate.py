import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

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
        0.0

    print("Accuracy:", acc)
    print("Sensitivity (Recall):", sensitivity)
    print("Specificity:", specificity)
    print("Positive Predictive Value (PPV):", ppv)
    print("Negative Predictive Value (NPV):", npv)
    print()

def get_classification_report(y, y_pred):
    print("\nClassification Report:")
    print(classification_report(y, y_pred))

def main():
    output_path = f"../data/outputs/260620-192343_rf_output_v1.1.csv"
    y_test, y_test_pred, y_test_proba = load_data(output_path)
    extracted_timestamp = output_path.split('/')[3].split('_')[0]
    get_confusion_matrix(y_test, y_test_pred, extracted_timestamp)
    get_metrics(y_test, y_test_pred)
    get_classification_report(y_test, y_test_pred)


######################################################################
# comparison_df = pd.DataFrame({
#     "Model": [
#         "Logistic Regression",
#         "SVM",
#         "Random Forest",
#         "XGBoost"
#     ],
#     "Accuracy": [
#         0.88,
#         0.88,
#         0.89,
#         0.89
#     ]
# })

# print(comparison_df)

# comparison_df.to_csv(
#     f"../results/model_comparison_{VERSION}.csv",
#     index=False
# )

if __name__ == "__main__":
    main()