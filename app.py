import os
import streamlit as st
import pandas as pd

from report_generator import generate_eda_report

from gemini_helper import explain_best_model


from preprocessing import (
    handle_missing_values,
    get_numerical_columns,
    get_categorical_columns,
    detect_problem_type
)

from visualization import (
    show_dataset_preview,
    show_shape,
    show_data_types,
    show_missing_values,
    show_unique_values,
    show_correlation_heatmap
)

from model_training import train_model
from automl import compare_models


st.set_page_config(
    page_title="ML Companion",
    layout="wide"
)

st.title("📊💻 ML Companion")
st.write("AI-powered Machine Learning Lab Assistant")


uploaded_file = st.file_uploader(
    "Upload CSV File",
    type=["csv"]
)


if uploaded_file is not None:

    df = pd.read_csv(uploaded_file)
    df.columns = df.columns.astype(str)

    original_df = df.copy()

    st.success("Dataset uploaded successfully!")

    st.subheader("Columns")
    st.write(df.columns.tolist())

    show_dataset_preview(df)

    st.subheader("Dataset Shape")
    show_shape(df)

    st.subheader("Data Types")
    show_data_types(df)

    st.subheader("Missing Values Before Treatment")
    show_missing_values(original_df)

    st.subheader("Summary Statistics")
    st.dataframe(df.describe())

    numerical_cols = get_numerical_columns(df)
    categorical_cols = get_categorical_columns(df)

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Numerical Columns")
        st.write(numerical_cols)

    with col2:
        st.subheader("Categorical Columns")
        st.write(categorical_cols)

    # ==============================
    # PREPROCESSING CONFIGURATION
    # ==============================

    st.subheader("Preprocessing Configuration")

    numerical_imputation = st.selectbox(
        "Numerical Imputation Method",
        [
            "Mean",
            "Median",
            "KNN Imputer"
        ]
    )

    categorical_imputation = st.selectbox(
        "Categorical Imputation Method",
        [
            "Mode",
            "Constant Value"
        ]
    )

    constant_value = "Unknown"

    if categorical_imputation == "Constant Value":
        constant_value = st.text_input(
            "Enter Constant Value",
            value="Unknown"
        )

    encoding_method = st.selectbox(
        "Encoding Method",
        [
            "One Hot Encoding",
            "Label Encoding"
        ]
    )

    scaling_method = st.selectbox(
        "Scaling Method",
        [
            "None",
            "StandardScaler",
            "MinMaxScaler"
        ]
    )

    df = handle_missing_values(
        df,
        numerical_method=numerical_imputation,
        categorical_method=categorical_imputation,
        constant_value=constant_value
    )

    st.success("Preprocessing configuration applied successfully.")

    st.subheader("Applied Preprocessing")

    st.info(f"""
Numerical Imputation: {numerical_imputation}

Categorical Imputation: {categorical_imputation}

Encoding Method: {encoding_method}

Scaling Method: {scaling_method}
""")

    st.subheader("Unique Values")
    show_unique_values(df)

    # ==============================
    # OUTLIER DETECTION
    # ==============================

    st.subheader("Outlier Detection - IQR Method")

    outlier_results = []

    for col in numerical_cols:

        q1 = df[col].quantile(0.25)
        q3 = df[col].quantile(0.75)

        iqr = q3 - q1

        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr

        outliers = df[
            (df[col] < lower_bound) |
            (df[col] > upper_bound)
        ]

        outlier_results.append({
            "Column": col,
            "Outlier Count": len(outliers),
            "Recommendation": (
                "Treat Outliers"
                if len(outliers) > 0
                else "No Action Needed"
            )
        })

    outlier_df = pd.DataFrame(outlier_results)
    st.dataframe(outlier_df)

    # ==============================
    # AI PREPROCESSING RECOMMENDATIONS
    # ==============================

    st.subheader("AI Preprocessing Recommendations")

    if original_df.isnull().sum().sum() > 0:
        st.info(
            "Missing values detected → Use Mean, Median, Mode, Constant Value, or KNN Imputer based on data type and distribution."
        )

    if len(categorical_cols) > 0:
        st.info(
            "Categorical columns detected → Use One-Hot Encoding for nominal data and Label Encoding for ordinal data."
        )

    if len(numerical_cols) > 0:
        st.info(
            "Numerical columns detected → Scaling is useful for Logistic Regression, KNN, SVM, Ridge, and Lasso."
        )

    if outlier_df["Outlier Count"].sum() > 0:
        st.info(
            "Outliers detected → Consider IQR treatment, capping, flooring, or transformation."
        )

    # ==============================
    # TARGET SELECTION
    # ==============================

    st.subheader("Target Column")

    target_column = st.selectbox(
        "Choose the column you want to predict",
        df.columns
    )

    st.success(f"Selected Target: {target_column}")

    problem_type = detect_problem_type(
        df,
        target_column
    )

    st.success(f"Detected Problem Type: {problem_type}")

    # ==============================
    # MODEL RECOMMENDATIONS
    # ==============================

    st.subheader("Recommended Models")

    if problem_type == "Classification":

        models = [
            "Logistic Regression",
            "Decision Tree",
            "Random Forest",
            "KNN",
            "SVM"
        ]

    else:

        models = [
            "Linear Regression",
            "Polynomial Regression",
            "Ridge Regression",
            "Lasso Regression",
            "Decision Tree Regressor",
            "Random Forest Regressor"
        ]

    st.dataframe(
        pd.DataFrame({
            "Recommended Models": models
        })
    )

    st.subheader("Why This Problem Type?")

    if problem_type == "Classification":
        st.info(
            "Classification is used when the target variable contains categories such as Yes/No, Pass/Fail, Spam/Not Spam, or class labels."
        )

    else:
        st.info(
            "Regression is used when the target variable is continuous, such as price, salary, marks, sales, or revenue."
        )

    # ==============================
    # METRICS
    # ==============================

    st.subheader("Train-Test Split Recommendation")
    st.info("Recommended Split: 80% Training Data | 20% Testing Data")

    st.subheader("Recommended Evaluation Metrics")

    if problem_type == "Classification":

        metrics_df = pd.DataFrame({
            "Metric": [
                "Accuracy",
                "Precision",
                "Recall",
                "F1 Score"
            ],
            "Purpose": [
                "Overall correctness",
                "Controls false positives",
                "Controls false negatives",
                "Balances precision and recall"
            ]
        })

    else:

        metrics_df = pd.DataFrame({
            "Metric": [
                "MAE",
                "MSE",
                "RMSE",
                "R² Score"
            ],
            "Purpose": [
                "Average absolute error",
                "Squared error",
                "Error in original units",
                "Explained variance"
            ]
        })

    st.dataframe(metrics_df)

    # ==============================
    # CORRELATION HEATMAP
    # ==============================

    st.subheader("Correlation Heatmap")
    show_correlation_heatmap(df)

    # ==============================
    # PIPELINE CODE GENERATOR
    # ==============================

    st.subheader("ML Pipeline Code Generator")

    pipeline_code = f'''
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score, r2_score

df = pd.read_csv("your_dataset.csv")

X = df.drop("{target_column}", axis=1)
y = df["{target_column}"]

X = pd.get_dummies(X)

problem_type = "{problem_type}"

if problem_type == "Classification":
    le = LabelEncoder()
    y = le.fit_transform(y)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

if problem_type == "Classification":
    model = RandomForestClassifier(random_state=42)
else:
    model = RandomForestRegressor(random_state=42)

model.fit(X_train, y_train)

predictions = model.predict(X_test)

if problem_type == "Classification":
    print("Accuracy:", accuracy_score(y_test, predictions))
else:
    print("R2 Score:", r2_score(y_test, predictions))
'''

    st.code(
        pipeline_code,
        language="python"
    )

    st.download_button(
        label="Download Pipeline Code",
        data=pipeline_code,
        file_name="ml_pipeline.py",
        mime="text/plain"
    )

    # ==============================
    # MODEL SELECTION
    # ==============================

    st.subheader("Model Selection")

    selected_model = st.selectbox(
        "Select Model",
        models
    )

    alpha = 1.0
    degree = 2

    if selected_model in [
        "Ridge Regression",
        "Lasso Regression"
    ]:

        alpha = st.slider(
            "Regularization Strength - Alpha",
            min_value=0.01,
            max_value=10.0,
            value=1.0
        )

    if selected_model == "Polynomial Regression":

        degree = st.slider(
            "Polynomial Degree",
            min_value=2,
            max_value=5,
            value=2
        )

    # ==============================
    # TRAIN SELECTED MODEL
    # ==============================

    st.subheader("Train Selected Model")

    if st.button("🚀 Train Model"):

        model, result_metrics, X = train_model(
            df=df,
            target_column=target_column,
            problem_type=problem_type,
            selected_model=selected_model,
            encoding_method=encoding_method,
            scaling_method=scaling_method,
            alpha=alpha,
            degree=degree
        )

        st.success(
            f"{selected_model} trained successfully!"
        )

        result_df = pd.DataFrame({
            "Metric": list(result_metrics.keys()),
            "Value": [
                round(value, 4)
                for value in result_metrics.values()
            ]
        })

        st.dataframe(result_df)

        if hasattr(model, "feature_importances_"):

            importance_df = pd.DataFrame({
                "Feature": X.columns,
                "Importance": model.feature_importances_
            })

            importance_df = importance_df.sort_values(
                by="Importance",
                ascending=False
            )

            st.subheader("Feature Importance Table")
            st.dataframe(importance_df)

            st.subheader("Feature Importance Chart")
            st.bar_chart(
                importance_df.set_index("Feature")
            )

    # ==============================
    # COMPARE ALL MODELS
    # ==============================

    st.subheader("Compare All Models")

    if st.button("Compare Models"):

        comparison_df = compare_models(
            df=df,
            target_column=target_column,
            problem_type=problem_type
        )

        st.dataframe(comparison_df)

        best_model = comparison_df.iloc[0]["Model"]

        st.success(
            f"🏆 Best Model: {best_model}"
        )


        st.subheader("Gemini Explanation")

        explanation = explain_best_model(
            dataset_shape=df.shape,
            target_column=target_column,
            problem_type=problem_type,
            comparison_df=comparison_df,
            numerical_cols=numerical_cols,
            categorical_cols=categorical_cols
        )

        st.write(explanation)

    # ==============================
    # DOWNLOAD TRAINED MODEL
    # ==============================

    st.subheader("Download Trained Model")

    if os.path.exists("trained_model.pkl"):

        with open("trained_model.pkl", "rb") as file:

            st.download_button(
                label="Download Model",
                data=file,
                file_name="trained_model.pkl",
                mime="application/octet-stream"
            )

    else:

        st.info("Train a model first to download the model file.")




    st.subheader("Download EDA Report")

    if st.button("Generate EDA Report"):

        report_path = generate_eda_report(
            df=df,
            target_column=target_column,
            problem_type=problem_type,
            numerical_cols=numerical_cols,
            categorical_cols=categorical_cols,
            outlier_df=outlier_df
        )

        with open(report_path, "rb") as file:
            st.download_button(
                label="Download EDA Report PDF",
                data=file,
                file_name="eda_report.pdf",
                mime="application/pdf"
            )




    # ==============================
    # AUTOML SUMMARY
    # ==============================

    st.subheader("AutoML Summary")

    st.info(f"""
Dataset Rows: {df.shape[0]}

Dataset Columns: {df.shape[1]}

Target Column: {target_column}

Problem Type: {problem_type}

Selected Model: {selected_model}

Numerical Imputation: {numerical_imputation}

Categorical Imputation: {categorical_imputation}

Encoding Method: {encoding_method}

Scaling Method: {scaling_method}
""")

else:

    st.info("Upload a CSV file to start.")