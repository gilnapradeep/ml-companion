import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, PolynomialFeatures

from sklearn.linear_model import (
    LinearRegression,
    LogisticRegression,
    Ridge,
    Lasso
)

from sklearn.tree import (
    DecisionTreeClassifier,
    DecisionTreeRegressor
)

from sklearn.ensemble import (
    RandomForestClassifier,
    RandomForestRegressor
)

from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from preprocessing import encode_features, scale_features


def train_model(
    df,
    target_column,
    problem_type,
    selected_model,
    encoding_method,
    scaling_method,
    alpha=1.0,
    degree=2
):
    X, y = encode_features(
        df,
        target_column,
        encoding_method
    )

    if problem_type == "Classification":
        target_encoder = LabelEncoder()
        y = target_encoder.fit_transform(y.astype(str))

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    X_train, X_test = scale_features(
        X_train,
        X_test,
        scaling_method
    )

    if problem_type == "Classification":

        if selected_model == "Logistic Regression":
            model = LogisticRegression(max_iter=1000)

        elif selected_model == "Decision Tree":
            model = DecisionTreeClassifier(random_state=42)

        elif selected_model == "Random Forest":
            model = RandomForestClassifier(random_state=42)

        elif selected_model == "KNN":
            model = KNeighborsClassifier()

        elif selected_model == "SVM":
            model = SVC()

        model.fit(X_train, y_train)
        predictions = model.predict(X_test)

        metrics = {
            "Accuracy": accuracy_score(y_test, predictions),
            "Precision": precision_score(y_test, predictions, average="weighted", zero_division=0),
            "Recall": recall_score(y_test, predictions, average="weighted", zero_division=0),
            "F1 Score": f1_score(y_test, predictions, average="weighted", zero_division=0)
        }

    else:

        if selected_model == "Linear Regression":
            model = LinearRegression()

        elif selected_model == "Polynomial Regression":
            poly = PolynomialFeatures(
                degree=degree,
                include_bias=False
            )

            X_train = poly.fit_transform(X_train)
            X_test = poly.transform(X_test)

            model = LinearRegression()

        elif selected_model == "Ridge Regression":
            model = Ridge(alpha=alpha)

        elif selected_model == "Lasso Regression":
            model = Lasso(alpha=alpha, max_iter=10000)

        elif selected_model == "Decision Tree Regressor":
            model = DecisionTreeRegressor(random_state=42)

        elif selected_model == "Random Forest Regressor":
            model = RandomForestRegressor(random_state=42)

        model.fit(X_train, y_train)
        predictions = model.predict(X_test)

        mse = mean_squared_error(y_test, predictions)

        metrics = {
            "MAE": mean_absolute_error(y_test, predictions),
            "MSE": mse,
            "RMSE": mse ** 0.5,
            "R² Score": r2_score(y_test, predictions)
        }

    joblib.dump(model, "trained_model.pkl")

    return model, metrics, X