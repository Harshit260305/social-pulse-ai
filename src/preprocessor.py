import pandas as pd
import re


def clean_text(text):

    if pd.isna(text):
        return ""

    text = str(text)

    # Remove URLs
    text = re.sub(r"https?://\S+", "", text)

    # Remove HTML tags
    text = re.sub(r"<[^>]+>", "", text)

    # Remove Reddit placeholders
    text = re.sub(
        r"\[(removed|deleted)\]",
        "",
        text,
        flags=re.IGNORECASE
    )

    # Remove extra whitespace
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def preprocessed_dataframe(df):

    df = df.copy()

    df["title"] = df["title"].fillna("")
    df["selftext"] = df["selftext"].fillna("")

    # Combine title and body
    df["full_text"] = df["title"] + " " + df["selftext"]

    # Clean combined text
    df["full_text"] = df["full_text"].apply(clean_text)

    # Remove empty documents
    df = df[df["full_text"] != ""]

    # Remove duplicate post IDs
    df = df.drop_duplicates(subset=["id"])

    return df.reset_index(drop=True)


if __name__ == "__main__":

    sample = "Python <b>is amazing</b>!!! https://example.com"

    print(clean_text(sample))