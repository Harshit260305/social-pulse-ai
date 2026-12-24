import requests
import pandas as pd
import time


def fetch_raw_data(subreddit, limit):

    url = "https://arctic-shift.photon-reddit.com/api/posts/search"

    params = {
        "subreddit": subreddit,
        "limit": limit,
        "fields": "id,title,selftext,score,num_comments,created_utc,subreddit"
    }

    max_retries = 3

    for attempt in range(max_retries):

        try:

            response = requests.get(
                url,
                params=params,
                timeout=30
            )

            response.raise_for_status()

            data = response.json()

            posts = data.get("data") or []

            return pd.DataFrame(posts)

        except requests.exceptions.RequestException as e:

            print(f"Attempt {attempt + 1}/{max_retries} failed: {e}")

            if attempt == max_retries - 1:
                raise

            print("Retrying in 5 seconds...")
            time.sleep(5)


def save_data(df, path):

    df.to_csv(path, index=False)


if __name__ == "__main__":

    df = fetch_raw_data("datascience", 100)

    save_data(df, "data/raw_posts_large.csv")