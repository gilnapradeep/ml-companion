from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas


def generate_eda_report(
    df,
    target_column,
    problem_type,
    numerical_cols,
    categorical_cols,
    outlier_df,
    file_name="eda_report.pdf"
):
    c = canvas.Canvas(file_name, pagesize=letter)

    width, height = letter

    y = height - 50

    c.setFont("Helvetica-Bold", 16)
    c.drawString(50, y, "ML Companion - EDA Report")

    y -= 40

    c.setFont("Helvetica", 11)

    lines = [
        f"Rows: {df.shape[0]}",
        f"Columns: {df.shape[1]}",
        f"Target Column: {target_column}",
        f"Problem Type: {problem_type}",
        "",
        f"Numerical Columns: {', '.join(numerical_cols)}",
        f"Categorical Columns: {', '.join(categorical_cols)}",
        "",
        "Missing Values:",
    ]

    missing = df.isnull().sum()

    for col, value in missing.items():
        lines.append(f"{col}: {value}")

    lines.append("")
    lines.append("Outlier Summary:")

    for _, row in outlier_df.iterrows():
        lines.append(
            f"{row['Column']}: {row['Outlier Count']} outliers - {row['Recommendation']}"
        )

    for line in lines:
        if y < 50:
            c.showPage()
            y = height - 50
            c.setFont("Helvetica", 11)

        c.drawString(50, y, str(line))
        y -= 18

    c.save()

    return file_name