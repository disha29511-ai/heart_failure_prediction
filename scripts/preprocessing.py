import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.preprocessing import StandardScaler

df = pd.read_csv("../data/raw/v1/heart.csv")
RAW_VERSION = "1"
PROCESSED_VERSION = "1"

df_raw = df.copy()

def encode(df_raw):
    """One-hot encode categorical columns and combine with numeric columns.
    
    Separates dataframe into categorical and numeric columns, applies one-hot
    encoding to categorical features, and concatenates the results back together.
    
    Args:
        df_raw (pd.DataFrame): Input dataframe with mixed categorical and numeric columns.
    
    Returns:
        pd.DataFrame: Encoded dataframe with one-hot encoded categorical features
            and numeric columns.
    """

    one_hot_encoder = OneHotEncoder()

    # Select only categorical columns
    categorical_cols = df_raw.select_dtypes(include=['object', 'category', 'str']).columns.tolist()
    numeric_cols = df_raw.select_dtypes(include=['int64', 'float64']).columns.tolist()

    print(f"Categorical columns: {categorical_cols}")
    print(f"Numeric columns: {numeric_cols}")

    # Fit and transform only categorical columns
    one_hot_encoder.fit(df_raw[categorical_cols])
    df_encoded = one_hot_encoder.transform(df_raw[categorical_cols])

    # Get feature names for encoded columns
    feature_names = one_hot_encoder.get_feature_names_out(categorical_cols)
    df_encoded = pd.DataFrame(data=df_encoded.toarray(), columns=feature_names)

    # Add back the numeric columns
    df_encoded = pd.concat([df_raw[numeric_cols].reset_index(drop=True), df_encoded], axis=1)
    df_encoded.shape

    return df_encoded

def train_test_split_data(X, y, stratify=None):
    """Split data into train and test sets and print class distribution statistics.
    
    Splits features and target into train/test sets (80/20 split) with optional
    stratification. Prints class distribution percentages for both sets.
    
    Args:
        X (pd.DataFrame): Feature matrix.
        y (pd.Series): Target variable.
        stratify (pd.Series, optional): Variable to stratify the split. Defaults to None.
    
    Returns:
        tuple: (X_train, X_test, y_train, y_test) split datasets.
    """
    if(stratify is not None):
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=stratify)
    else:
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    y_train.value_counts()

    a = y_train.value_counts()[1]
    b = y_train.value_counts()[0]
    print(a), print(b)
    print(f"% of Heart Failure:{a/(a+b) * 100: .2f}%")
    print(f"% of Non Heart Failure:{b/(a+b) * 100: .2f}%")

    a = y_test.value_counts()[1]
    b = y_test.value_counts()[0]
    print(a), print(b)
    print(f"% of Heart Failure:{a/(a+b) * 100: .2f}%")
    print(f"% of Non Heart Failure:{b/(a+b) * 100: .2f}%")

    return X_train, X_test, y_train, y_test

def get_processed_path(type):
    """Build file path for processed data files.
    
    Constructs the output path for processed CSV files with version suffix.
    
    Args:
        type (str): File type identifier (e.g., 'X_train', 'y_test').
    
    Returns:
        str: Full path to the processed file with version appended.
    """
    return f"../data/processed//{type}_v{RAW_VERSION}.{PROCESSED_VERSION}.csv"

def main():
    ### Encoding
    df = encode(df_raw)

    ### Train Test Split
    y = df['HeartDisease']
    X = df.drop('HeartDisease', axis=1)
    train_test_split_data(X, y)
    X_train, X_test, y_train, y_test = train_test_split_data(X, y, stratify=y)

    ### Standardisation
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    X_train_scaled = pd.DataFrame(X_train_scaled, columns=X_train.columns, index=X_train.index)
    X_test_scaled = pd.DataFrame(X_test_scaled, columns=X_test.columns, index=X_test.index)

    ### save y_train, y_test, X_test
    X_train_scaled.to_csv(get_processed_path("X_train"))
    y_train.to_csv(get_processed_path("y_train"))
    X_test_scaled.to_csv(get_processed_path("X_test"))
    y_test.to_csv(get_processed_path("y_test"))

if __name__ == "__main__":
    main()