# 🫀 Heart Failure Prediction

Early detection of heart disease can dramatically improve patient outcomes. In this project, we:

1. **Load and explore** the clinical heart failure dataset to find underlying patient distribution trends.
2. **Impute and encode** features using programmatic version control, standard scaling, and One-Hot Encoding.
3. **Train and compare** several classification models:
    * Logistic Regression (baseline statistical model)
    * Support Vector Machine (SVC for non-linear boundaries)
    * Random Forest Classifier (ensemble bagging method)
    * XGBoost Classifier (gradient boosting framework)
    * Multi-Layer Perceptron (scheduled neural network implementation)
4. **Evaluate models** using UMAP clusters, accuracy, precision, recall, F1-score, and confusion matrices.
5. **Present findings** and visualize error matrices using exported Seaborn charts.

---

## 🧠 Methodology

1. **Exploratory Data Analysis**:
    * Project high-dimensional patient data using UMAP embeddings
    * Analyze gender distributions and demographic cholesterol metrics
    * Isolate feature distribution shapes across binary target classes (`HeartDisease`)

2. **Preprocessing & Feature Engineering**:
    * Establish explicit `RAW_VERSION` and `PROCESSED_VERSION` pipelines
    * Standardize numeric attributes using `StandardScaler`
    * Apply `OneHotEncoder` wrappers to isolate categorical features cleanly

3. **Modeling**:
    * Logistic Regression: baseline statistical classification
    * Support Vector Machine: non-linear kernel boundary separation
    * Tree-Based Ensembles: Random Forest bagging and optimized XGBoost frameworks
    * Neural Networks: structural implementation roadmap for a Multi-Layer Perceptron (MLP)

4. **Evaluation**:
    * Confusion matrix analysis via Seaborn visual heatmaps
    * Tracking core performance criteria (Accuracy, Recall, Precision, F1-Score)
    * Evaluation metric optimizations focused on minimizing clinical false negatives

---

## 📊 Results Summary

| Model | Accuracy |
| :--- | ---: |
| Logistic Regression | 0.88 |
| SVM | 0.88 |
| Random Forest | 0.89 |
| XGBoost | 0.89 |

---

## 🚀 Getting Started

1. **Run scripts** in order:
    * `eda.py` to analyze gender distribution, check cholesterol trends, and project high-dimensional data using UMAP.
    * `preprocessing.py` to handle dataset tracking, scale continuous variables, and run feature category encoding loops.
    * `training.py` to train the suite of predictive classifiers and outline artificial neural network integration parameters.
    * `evaluate.py` to ingest the best model outputs and display confusion matrix metrics.

2. **Track documentation** and view execution results within the generated performance plots.
