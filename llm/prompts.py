import pandas as pd
import json


def build_context(df):

    total_posts = len(df)

    # Sentiment distribution
    sentiment_distribution = (
        df["sentiment"]
        .value_counts(normalize=True)
        .mul(100)
        .round(2)
        .to_dict()
    )

    # Emotion distribution
    emotion_distribution = (
        df["emotion"]
        .value_counts(normalize=True)
        .mul(100)
        .round(2)
        .to_dict()
    )

    # Exclude unclassified posts from topic analysis
    topic_df = df[df["topic_id"] != -1]

    # Topic distribution
    topic_distribution = (
        topic_df["topic_name"]
        .value_counts()
        .to_dict()
    )

    # Engagement analysis
    engagement = (
        topic_df.groupby("topic_name")
        .agg(
            post_count=("id", "count"),
            average_score=("score", "mean"),
            average_comments=("num_comments", "mean")
        )
        .round(2)
        .reset_index()
        .sort_values("average_comments", ascending=False)
    )

    context = {
        "data_source": "Cached Reddit dataset",
        "subreddits": df["subreddit"].dropna().unique().tolist(),
        "total_posts": total_posts,
        "sentiment_distribution_percent": sentiment_distribution,
        "emotion_distribution_percent": emotion_distribution,
        "topic_distribution": topic_distribution,
        "unclassified_posts": int((df["topic_id"] == -1).sum()),
        "average_score": round(float(df["score"].mean()), 2),
        "average_comments": round(float(df["num_comments"].mean()), 2),
        "topic_engagement": engagement.to_dict(orient="records")
    }

    return context


def build_insight_prompt(context):

    context_json = json.dumps(context, indent=2)

    prompt = f"""
You are a professional social media data analyst working
for Social Pulse AI, a social media intelligence platform.

Analyze the following Reddit dataset statistics.

DATA:
{context_json}

Generate a professional analytical report with these sections:

1. Executive Summary
   - Summarize the overall community discussions.

2. Sentiment Analysis
   - Explain the sentiment distribution.
   - Highlight meaningful observations.

3. Emotion Analysis
   - Identify dominant predicted emotions.
   - Explain relevant emotional patterns.

4. Topic Analysis
   - Identify the most frequently discussed topics.
   - Translate technical topic names into readable labels.

5. Engagement Analysis
   - Identify topics with higher average engagement.
   - Compare scores and comment counts.
   - Consider the number of posts in each topic.

6. Actionable Recommendations
   - Provide three practical recommendations supported
     by the supplied statistics.

7. Data Limitations
   - Explain limitations of the dataset and analysis.

IMPORTANT RULES:
- Use only the provided data.
- Do not invent statistics or events.
- Support observations with numerical evidence.
- Distinguish observations from interpretations.
- Treat sentiment and emotion labels as model predictions.
- Do not infer toxicity or polarization from sentiment alone.
- Do not claim causal relationships.
- Do not describe cached data as live data.
- Do not claim that frequent topics are growing over time.
- Keep the report concise and professional.
- Use Markdown formatting.
- Copy all numerical values exactly from the supplied data.
- Never invent, estimate, or modify topic counts.
- Ensure topic counts are consistent across all sections.
- Do not infer the causes of predicted emotions without
  supporting post-level evidence.
- Do not claim statistical correlation unless a correlation
  coefficient is provided.
- Do not claim statistical significance without statistical tests.
- Treat recommendations as suggestions, not guaranteed outcomes.
- Clearly distinguish measured statistics from hypotheses.
- Do not introduce additional numerical values unless they
  can be directly derived from the supplied data.
"""

    return prompt