from pathlib import Path

import pandas as pd

from llm.prompts import (
    build_context,
    build_insight_prompt
)

from llm.gemini import generate_response


BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "final_results.csv"

OUTPUT_PATH = BASE_DIR / "data" / "ai_insights.md"


def run_insight_pipeline():

    print("[1/4] Loading analyzed dataset...")

    df = pd.read_csv(DATA_PATH)

    if df.empty:
        raise ValueError("The analyzed dataset is empty.")

    print(f"Loaded {len(df)} posts")

    print("[2/4] Building statistical context...")

    context = build_context(df)

    print("[3/4] Generating AI insights...")

    prompt = build_insight_prompt(context)

    insights = generate_response(prompt)

    if not insights or not insights.strip():
        raise ValueError("Gemini returned an empty response.")

    print("[4/4] Saving AI insights...")

    OUTPUT_PATH.write_text(
        insights,
        encoding="utf-8"
    )

    print("\nAI insights generated successfully!")
    print(f"Saved to: {OUTPUT_PATH}")

    return insights


if __name__ == "__main__":

    insights = run_insight_pipeline()

    print("\n" + "=" * 60)
    print(insights)