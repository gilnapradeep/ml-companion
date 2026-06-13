import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler, PolynomialFeatures

from sklearn.metrics import accuracy_score, r2_score

from sklearn.linear_model import (
    LogisticRegression,
    LinearRegression,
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


def compare_models(df, target_column, problem_type):
    X = df.drop(target_column, axis=1)
    y = df[target_column]

    X = pd.get_dummies(X)

    if problem_type == "Classification":
        encoder = LabelEncoder()
        y = encoder.fit_transform(y)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    results = []

    if problem_type == "Classification":
        models = {
            "Logistic Regression": LogisticRegression(max_iter=1000),
            "Decision Tree": DecisionTreeClassifier(random_state=42),
            "Random Forest": RandomForestClassifier(random_state=42),
            "KNN": KNeighborsClassifier(),
            "SVM": SVC()
        }

    else:
        models = {
            "Linear Regression": LinearRegression(),
            "Polynomial Regression": LinearRegression(),
            "Ridge Regression": Ridge(alpha=1.0),
            "Lasso Regression": Lasso(alpha=1.0, max_iter=10000),
            "Decision Tree Regressor": DecisionTreeRegressor(random_state=42),
            "Random Forest Regressor": RandomForestRegressor(random_state=42)
        }

    for name, model in models.items():

        X_train_model = X_train.copy()
        X_test_model = X_test.copy()

        if name in [
            "Logistic Regression",
            "KNN",
            "SVM",
            "Ridge Regression",
            "Lasso Regression"
        ]:
            scaler = StandardScaler()
            X_train_model = scaler.fit_transform(X_train_model)
            X_test_model = scaler.transform(X_test_model)

        if name == "Polynomial Regression":
            poly = PolynomialFeatures(
                degree=2,
                include_bias=False
            )

            X_train_model = poly.fit_transform(X_train_model)
            X_test_model = poly.transform(X_test_model)

        model.fit(X_train_model, y_train)

        predictions = model.predict(X_test_model)

        if problem_type == "Classification":
            score = accuracy_score(y_test, predictions)
            metric_name = "Accuracy"
        else:
            score = r2_score(y_test, predictions)
            metric_name = "R² Score"

        results.append({
            "Model": name,
            metric_name: round(score, 4)
        })

    result_df = pd.DataFrame(results)

    score_column = (
        "Accuracy"
        if problem_type == "Classification"
        else "R² Score"
    )

    return result_df.sort_values(
        by=score_column,
        ascending=False
    )