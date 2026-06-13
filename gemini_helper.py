import os
import streamlit as st
from google import genai


def get_gemini_api_key():
    if "GEMINI_API_KEY" in st.secrets:
        return st.secrets["GEMINI_API_KEY"]

    return os.getenv("GEMINI_API_KEY")


def explain_best_model(
    dataset_shape,
    target_column,
    problem_type,
    comparison_df,
    numerical_cols,
    categorical_cols
):
    api_key = get_gemini_api_key()

    if not api_key:
        return "Gemini API key not found. Add GEMINI_API_KEY in Streamlit Secrets."

    client = genai.Client(api_key=api_key)

    prompt = f"""
Explain why the best model performed better.

Dataset Shape: {dataset_shape}
Target Column: {target_column}
Problem Type: {problem_type}
Numerical Columns: {numerical_cols}
Categorical Columns: {categorical_cols}

Model Comparison:
{comparison_df.to_string(index=False)}

Explain in simple student-friendly language.
"""

    try:
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt
        )
        return response.text

    except Exception as e:
        return f"Gemini API Error: {e}"