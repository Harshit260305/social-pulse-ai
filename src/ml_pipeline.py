import pandas as pd
import requests

from pathlib import Path

from bertopic import BERTopic

from src.fetch_reddit import fetch_raw_data
from src.preprocessor import preprocessed_dataframe

from ml.sentiment import (
    load_sentiment_pipeline,
    analyze_sentiment
)

from ml.emotion import (
    load_emotion_pipeline,
    analyze_emotion
)


# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data"

MODEL_PATH = BASE_DIR / "models" / "bertopic_model"


def run_pipeline(subreddit="datascience", limit=100):

    DATA_DIR.mkdir(exist_ok=True)

    # Step 1: Fetch Reddit data
    print("[1/6] Fetching Reddit data...")

    try:
        df = fetch_raw_data(subreddit, limit)
        print("Data source: Arctic Shift API")

    except requests.exceptions.RequestException as e:

        print(f"API unavailable: {e}")
        print("Attempting to use local dataset...")

        fallback_path = DATA_DIR / "raw_posts_large.csv"

        if not fallback_path.exists():
            raise FileNotFoundError(
                "API unavailable and local dataset not found."
            ) from e

        df = pd.read_csv(fallback_path)

        df = df[
            df["subreddit"].str.lower() == subreddit.lower()
        ].head(limit).copy()

        print("Data source: Cached local dataset")


    if df.empty:
        raise ValueError("No posts found.")

    print(f"Fetched {len(df)} posts")

    # Step 2: Preprocess data
    print("[2/6] Preprocessing data...")

    df = preprocessed_dataframe(df)

    if df.empty:
        raise ValueError("No valid posts after preprocessing.")

    # Step 3: Sentiment analysis
    print("[3/6] Running sentiment analysis...")

    sentiment_pipeline = load_sentiment_pipeline()

    sentiment_results = [
        analyze_sentiment(text, sentiment_pipeline)
        for text in df["full_text"]
    ]

    df["sentiment"] = [
        result["sentiment"]
        for result in sentiment_results
    ]

    df["sentiment_score"] = [
        result["confidence"]
        for result in sentiment_results
    ]

    # Step 4: Emotion detection
    print("[4/6] Running emotion detection...")

    emotion_pipeline = load_emotion_pipeline()

    emotion_results = [
        analyze_emotion(text, emotion_pipeline)
        for text in df["full_text"]
    ]

    df["emotion"] = [
        result["emotion"]
        for result in emotion_results
    ]

    df["emotion_score"] = [
        result["confidence"]
        for result in emotion_results
    ]

    # Step 5: Topic modeling
    print("[5/6] Running topic inference...")

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"BERTopic model not found: {MODEL_PATH}"
        )

    topic_model = BERTopic.load(str(MODEL_PATH))

    df["topic_id"] = -1
    df["topic_name"] = "Unclassified"

    # Only use sufficiently long documents
    valid_mask = (
        df["full_text"].str.split().str.len() >= 5
    )

    documents = df.loc[
        valid_mask, "full_text"
    ].tolist()

    if documents:

        topics, _ = topic_model.transform(documents)

        df.loc[valid_mask, "topic_id"] = topics

        topic_info = topic_model.get_topic_info()

        topic_mapping = (
            topic_info.set_index("Topic")["Name"].to_dict()
        )

        topic_mapping[-1] = "Outlier / Miscellaneous"

        df.loc[valid_mask, "topic_name"] = [
            topic_mapping.get(topic, "Unknown")
            for topic in topics
        ]

    # Step 6: Save final results
    print("[6/6] Saving final results...")

    output_path = DATA_DIR / "final_results.csv"

    df.to_csv(output_path, index=False)

    print("\nPipeline completed successfully!")
    print(f"Total processed posts: {len(df)}")
    print(f"Results saved to: {output_path}")

    return df


if __name__ == "__main__":

    df = run_pipeline(
        subreddit="datascience",
        limit=100
    )

    print(df.head())