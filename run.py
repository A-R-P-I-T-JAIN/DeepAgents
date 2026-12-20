
from dotenv import load_dotenv
from pathlib import Path
from uuid import uuid4
import argparse

from agent import build_agent


def parse_args():
    parser = argparse.ArgumentParser(
        description="Analyze a CSV using a Deep Agent."
    )

    parser.add_argument(
        "csv",
        nargs="?",
        default="sample_sales.csv",
        help="CSV filename inside the data directory.",
    )

    return parser.parse_args()


def main():
    load_dotenv()

    project_root = Path(__file__).resolve().parent
    args = parse_args()

    csv_path = (project_root / "data" / args.csv).resolve()

    if not csv_path.is_file():
        raise FileNotFoundError(
            f"CSV file not found: {csv_path}"
        )

    agent = build_agent(project_root)

    request = f"""
    Analyze the dataset /data/{args.csv}.

    Follow your complete analysis workflow.

    Generate:
    1. A detailed Markdown analysis report.
    2. An executive summary.
    3. Relevant PNG charts.

    Save all generated files inside /outputs/.
    """

    config = {
        "configurable": {
            "thread_id": str(uuid4())
        }
    }

    result = agent.invoke(
        {
            "messages": [
                {"role": "user", "content": request}
            ]
        },
        config=config,
    )

    print("\n===== AGENT RESPONSE =====\n")
    print(result["messages"][-1].content)

    print("\nCheck the outputs folder for generated files.")


if __name__ == "__main__":
    main()
