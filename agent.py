
import json
from pathlib import Path

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from deepagents import create_deep_agent
from deepagents.backends import FilesystemBackend
from langchain.tools import tool
from langchain.agents.middleware import TodoListMiddleware


SYSTEM_PROMPT = """
You are a careful senior data analyst.

Your job is to analyze CSV files and produce useful, accurate reports.

Follow this workflow:
1. Inspect the available project files.
2. Create an analysis plan.
3. Use the analyze_csv tool to inspect and analyze the dataset.
4. Interpret the statistical results.
5. Review the generated charts.
6. Write a detailed Markdown report to /outputs/analysis_report.md.
7. Write a concise executive summary to /outputs/executive_summary.md.
8. Reference the generated charts in the report using relative Markdown paths.

Important:
- Never invent statistics or conclusions.
- Distinguish correlation from causation.
- Mention missing values, duplicates, and data-quality limitations.
- Explain important findings in understandable language.
- Use the actual analysis results.
"""


def build_agent(project_root: Path):

    project_root = project_root.resolve()
    data_dir = project_root / "data"
    output_dir = project_root / "outputs"

    data_dir.mkdir(exist_ok=True)
    output_dir.mkdir(exist_ok=True)

    @tool
    def analyze_csv(filename: str) -> str:
        """Analyze a CSV file from the project's data directory.

        Calculates dataset dimensions, column types, missing values,
        duplicates, descriptive statistics, and correlations.
        Generates relevant PNG charts in the outputs directory.

        Args:
            filename: Name of the CSV file inside the data directory.
        """

        # Only allow a filename, not an arbitrary filesystem path.
        if Path(filename).name != filename or not filename.lower().endswith(".csv"):
            return "Error: Provide only a CSV filename from the data directory."

        csv_path = (data_dir / filename).resolve()

        if not csv_path.is_relative_to(data_dir.resolve()):
            return "Error: Invalid CSV path."

        if not csv_path.is_file():
            return f"Error: CSV file not found: {filename}"

        try:
            df = pd.read_csv(csv_path)

            if df.empty:
                return "Error: The CSV contains no data rows."

            numeric_df = df.select_dtypes(include="number")
            categorical_df = df.select_dtypes(
                include=["object", "category", "bool"]
            )

            missing = df.isnull().sum()
            duplicate_count = int(df.duplicated().sum())

            result = {
                "filename": filename,
                "rows": int(df.shape[0]),
                "columns": int(df.shape[1]),
                "column_names": list(df.columns),
                "data_types": {
                    col: str(dtype)
                    for col, dtype in df.dtypes.items()
                },
                "missing_values": {
                    col: int(count)
                    for col, count in missing.items()
                },
                "duplicate_rows": duplicate_count,
                "descriptive_statistics": (
                    numeric_df.describe().round(2).to_dict()
                ),
                "categorical_columns": list(categorical_df.columns),
                "charts": [],
            }

            # Numeric column histograms
            for col in numeric_df.columns[:6]:
                plt.figure(figsize=(8, 5))
                numeric_df[col].dropna().hist(bins=20)
                plt.title(f"Distribution of {col}")
                plt.xlabel(col)
                plt.ylabel("Frequency")
                plt.tight_layout()

                chart_name = f"{col}_distribution.png"
                plt.savefig(output_dir / chart_name)
                plt.close()

                result["charts"].append(f"/outputs/{chart_name}")

            # Correlation heatmap
            if len(numeric_df.columns) >= 2:
                plt.figure(figsize=(10, 7))
                corr = numeric_df.corr()
                plt.imshow(corr, cmap="coolwarm", aspect="auto")
                plt.colorbar()
                plt.xticks(
                    range(len(corr.columns)),
                    corr.columns,
                    rotation=45,
                    ha="right",
                )
                plt.yticks(range(len(corr.columns)), corr.columns)
                plt.title("Correlation Heatmap")
                plt.tight_layout()

                chart_name = "correlation_heatmap.png"
                plt.savefig(output_dir / chart_name)
                plt.close()

                result["charts"].append(f"/outputs/{chart_name}")

            return json.dumps(result, indent=2, default=str)

        except Exception as exc:
            return f"Analysis failed: {type(exc).__name__}: {exc}"

    backend = FilesystemBackend(
        root_dir=project_root,
        virtual_mode=True,
    )

    model = "google_genai:gemini-3.5-flash-lite"

    agent = create_deep_agent(
        model=model,
        backend=backend,
        tools=[analyze_csv],
        middleware=[TodoListMiddleware()],
        system_prompt=SYSTEM_PROMPT,
    )

    return agent
