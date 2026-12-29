import os
from pathlib import Path

from dotenv import load_dotenv
from google import genai


BASE_DIR = Path(__file__).resolve().parent.parent

load_dotenv(BASE_DIR / ".env")

MODEL_NAME = "gemini-3.5-flash-lite"


def load_gemini_client():

    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        raise ValueError(
            "GEMINI_API_KEY not found in environment variables."
        )

    client = genai.Client(api_key=api_key)

    return client


def generate_response(prompt):

    client = load_gemini_client()

    try:

        response = client.models.generate_content(
            model=MODEL_NAME,
            contents=prompt
        )

        return response.text

    finally:
        client.close()


if __name__ == "__main__":

    test_prompt = """
    You are a social media data analyst.

    A Reddit community has the following sentiment distribution:

    Positive: 20%
    Negative: 15%
    Neutral: 65%

    Provide a short analytical summary in three bullet points.
    """

    print("Testing Gemini text generation...\n")

    result = generate_response(test_prompt)

    print(result)