import pandas as pd
from sklearn.impute import KNNImputer
from sklearn.preprocessing import LabelEncoder, StandardScaler, MinMaxScaler


def get_numerical_columns(df):
    return df.select_dtypes(include=["int64", "float64"]).columns.tolist()


def get_categorical_columns(df):
    return df.select_dtypes(include=["object"]).columns.tolist()


def handle_missing_values(
    df,
    numerical_method="Median",
    categorical_method="Mode",
    constant_value="Unknown"
):
    df = df.copy()

    numerical_cols = get_numerical_columns(df)
    categorical_cols = get_categorical_columns(df)

    if numerical_method == "Mean":
        for col in numerical_cols:
            df[col] = df[col].fillna(df[col].mean())

    elif numerical_method == "Median":
        for col in numerical_cols:
            df[col] = df[col].fillna(df[col].median())

    elif numerical_method == "KNN Imputer":
        if len(numerical_cols) > 0:
            imputer = KNNImputer(n_neighbors=5)
            df[numerical_cols] = imputer.fit_transform(df[numerical_cols])

    if categorical_method == "Mode":
        for col in categorical_cols:
            if not df[col].mode().empty:
                df[col] = df[col].fillna(df[col].mode()[0])
            else:
                df[col] = df[col].fillna(constant_value)

    elif categorical_method == "Constant Value":
        for col in categorical_cols:
            df[col] = df[col].fillna(constant_value)

    return df


def encode_features(df, target_column, encoding_method):
    df = df.copy()

    X = df.drop(target_column, axis=1)
    y = df[target_column]

    if encoding_method == "One Hot Encoding":
        X = pd.get_dummies(X)

    elif encoding_method == "Label Encoding":
        for col in X.select_dtypes(include=["object"]).columns:
            encoder = LabelEncoder()
            X[col] = encoder.fit_transform(X[col].astype(str))

    return X, y


def scale_features(X_train, X_test, scaling_method):
    if scaling_method == "StandardScaler":
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)

    elif scaling_method == "MinMaxScaler":
        scaler = MinMaxScaler()
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)

    return X_train, X_test


def detect_problem_type(df, target_column):
    unique_values = df[target_column].nunique()

    if df[target_column].dtype == "object" or unique_values <= 10:
        return "Classification"

    return "Regression"