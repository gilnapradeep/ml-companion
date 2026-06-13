import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt


def show_dataset_preview(df):
    st.subheader("Dataset Preview")
    st.dataframe(df.head())


def show_shape(df):
    rows, cols = df.shape

    c1, c2 = st.columns(2)

    with c1:
        st.metric("Rows", rows)

    with c2:
        st.metric("Columns", cols)


def show_data_types(df):
    dtype_df = df.dtypes.astype(str).reset_index()
    dtype_df.columns = ["Column", "Data Type"]
    st.dataframe(dtype_df)


def show_missing_values(df):
    missing = df.isnull().sum().reset_index()
    missing.columns = ["Column", "Missing Values"]

    missing["Missing Percentage"] = (
        missing["Missing Values"] / len(df)
    ) * 100

    st.dataframe(missing)


def show_unique_values(df):
    unique_df = pd.DataFrame({
        "Column": df.columns,
        "Unique Values": [df[col].nunique() for col in df.columns]
    })

    st.dataframe(unique_df)


def show_correlation_heatmap(df):
    numeric_df = df.select_dtypes(include=["int64", "float64"])

    if numeric_df.shape[1] < 2:
        st.info("Not enough numerical columns for correlation heatmap.")
        return

    corr = numeric_df.corr()

    fig, ax = plt.subplots(figsize=(10, 6))
    im = ax.imshow(corr)

    ax.set_xticks(range(len(corr.columns)))
    ax.set_yticks(range(len(corr.columns)))

    ax.set_xticklabels(corr.columns, rotation=90)
    ax.set_yticklabels(corr.columns)

    fig.colorbar(im, ax=ax)
    st.pyplot(fig)