import os
from dotenv import load_dotenv
from google import genai

load_dotenv()

client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY")
)


def explain_best_model(
    dataset_shape,
    target_column,
    problem_type,
    comparison_df,
    numerical_cols,
    categorical_cols
):
    prompt = f"""
You are an AI Machine Learning mentor.

Explain why the best model performed better for this dataset.

Dataset Shape:
{dataset_shape}

Target Column:
{target_column}

Problem Type:
{problem_type}

Numerical Columns:
{numerical_cols}

Categorical Columns:
{categorical_cols}

Model Comparison Results:
{comparison_df.to_string(index=False)}

Explain in simple student-friendly language:
1. Which model performed best
2. Why it may have performed better
3. What this tells us about the dataset
4. Whether overfitting may be possible
5. What improvement can be tried next
"""

    try:
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt
        )

        return response.text

    except Exception as e:
        return f"Gemini API Error: {e}"