from pathlib import Path

import pandas as pd
import streamlit as st
import plotly.express as px

import sys
from datetime import datetime


# ==============================
# Page Configuration
# ==============================

st.set_page_config(
    page_title="Social Pulse AI",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==============================
# Custom UI Styling
# ==============================

st.markdown("""
<style>

    /* Main container */
    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }

    /* KPI Cards */
    div[data-testid="stMetric"] {
        background-color: #1E293B;
        border: 1px solid #334155;
        padding: 20px;
        border-radius: 12px;
    }

    div[data-testid="stMetricValue"] {
        color: #818CF8;
        font-weight: 700;
    }

    /* Sidebar */
    section[data-testid="stSidebar"] {
        border-right: 1px solid #334155;
    }

    /* Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 12px;
    }

    .stTabs [data-baseweb="tab"] {
        height: 50px;
        padding: 10px 20px;
        border-radius: 8px;
        font-weight: 600;
    }

    /* Buttons */
    .stButton > button,
    .stDownloadButton > button {
        border-radius: 8px;
        font-weight: 600;
    }

    /* Dataframes */
    div[data-testid="stDataFrame"] {
        border: 1px solid #334155;
        border-radius: 10px;
    }

    /* Hide default footer */
    footer {
        visibility: hidden;
    }

</style>
""", unsafe_allow_html=True)


# ==============================
# File Paths
# ==============================

BASE_DIR = Path(__file__).resolve().parent.parent

if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from llm.gemini import generate_response
from llm.prompts import build_context, build_insight_prompt

DATA_PATH = BASE_DIR / "data" / "final_results.csv"

INSIGHTS_PATH = BASE_DIR / "data" / "ai_insights.md"


# ==============================
# Load Dataset
# ==============================

@st.cache_data
def load_data(file_path, modified_time):

    return pd.read_csv(file_path)


if not DATA_PATH.exists():

    st.error("Analyzed dataset not found. Run the ML pipeline first.")

    st.stop()

df = load_data(DATA_PATH, DATA_PATH.stat().st_mtime)

if df.empty:

    st.warning("The analyzed dataset is empty.")

    st.stop()

# ==============================
# Human-Readable Topic Names
# ==============================

TOPIC_LABELS = {
    "0_sparse_scan_self_columns":
        "Sparse Data & Column Operations",

    "1_ai_data_coding_just":
        "AI, Coding & Data Tasks",

    "2_treatment_synthetic_causal inference_inference":
        "Causal Inference & Synthetic Data",

    "3_data_work_ve_working":
        "Data Work & Professional Practice",

    "4_transitioning_thread_questions_education":
        "Career Transitions & Education",

    "5_job_role_salary_year":
        "Job Roles, Salaries & Career Tenure",

    "6_hosted_platform_dataset_dataset hosted":
        "Hosted Datasets & Platforms"
}

SENTIMENT_COLORS = {
    "positive": "#22C55E",
    "negative": "#EF4444",
    "neutral": "#94A3B8"
}

EMOTION_COLORS = {
    "neutral": "#94A3B8",
    "joy": "#FACC15",
    "sadness": "#3B82F6",
    "anger": "#EF4444",
    "fear": "#A855F7",
    "surprise": "#F97316",
    "disgust": "#84CC16"
}

df = df.copy()

df["topic_name"] = df["topic_name"].replace(TOPIC_LABELS)


# ==============================
# Application Header
# ==============================

st.title("📊 Social Pulse AI")

st.markdown(
    "##### AI-Powered Social Media Intelligence Platform"
)

st.caption(
    "Transforming social media conversations into actionable "
    "insights using NLP, Machine Learning and Generative AI."
)

st.divider()


# ==============================
# Sidebar
# ==============================

with st.sidebar:

    st.header("Social Pulse AI")

    st.subheader("Dataset Information")

    st.warning("Data Source: Cached Reddit Dataset")

    st.write("**Platform:** Reddit")

    st.write(
        "**Subreddit:**",
        ", ".join(df["subreddit"].dropna().unique())
    )

    st.write("**Total Posts:**", len(df))

    st.divider()

    st.subheader("Dataset Filters")

    selected_sentiments = st.multiselect(
        "Filter by Sentiment",
        options=sorted(df["sentiment"].dropna().unique()),
        default=sorted(df["sentiment"].dropna().unique()),
        key="global_sentiment_filter"
    )

    selected_emotions = st.multiselect(
        "Filter by Emotion",
        options=sorted(df["emotion"].dropna().unique()),
        default=sorted(df["emotion"].dropna().unique()),
        key="global_emotion_filter"
    )

    selected_topics = st.multiselect(
        "Filter by Topic",
        options=sorted(df["topic_name"].dropna().unique()),
        default=sorted(df["topic_name"].dropna().unique()),
        key="global_topic_filter_v2"
    )

    st.divider()
    
    st.subheader("Technology Stack")

    st.markdown("""
    - RoBERTa Sentiment Analysis
    - DistilRoBERTa Emotion Detection
    - BERTopic
    - Gemini AI
    - Streamlit
    - Plotly
    """)

# ==============================
# Global Dataset Filtering
# ==============================

full_df = df.copy()

df = df[
    df["sentiment"].isin(selected_sentiments)
    & df["emotion"].isin(selected_emotions)
    & df["topic_name"].isin(selected_topics)
].copy()

st.caption(
    f"Displaying {len(df)} of {len(full_df)} posts"
)

if df.empty:

    st.warning(
        "No posts match your selected filters. "
        "Please adjust the sidebar filters."
    )

    st.stop()

# ==============================
# Dashboard Tabs
# ==============================

overview_tab, sentiment_tab, emotion_tab, topic_tab, insights_tab = st.tabs([
    "📊 Overview",
    "😊 Sentiment",
    "🎭 Emotions",
    "🔍 Topics",
    "🤖 AI Insights"
])


# ==============================
# Overview Tab
# ==============================

with overview_tab:

    st.header("Community Overview")

    st.download_button(
        label="📥 Download Filtered Dataset",
        data=df.to_csv(index=False).encode("utf-8"),
        file_name="social_pulse_filtered_data.csv",
        mime="text/csv",
        key="download_filtered_dataset"
    )

    total_posts = len(df)

    total_topics = df.loc[
        df["topic_id"] != -1,
        "topic_id"
    ].nunique()

    average_score = df["score"].mean()

    average_comments = df["num_comments"].mean()

    classified_posts = (df["topic_id"] != -1).sum()

    topic_coverage = classified_posts / total_posts * 100


    # KPI Cards

    col1, col2, col3, col4, col5 = st.columns(5)

    col1.metric("Total Posts", total_posts)

    col2.metric("Discovered Topics", total_topics)

    col3.metric("Average Score", f"{average_score:.2f}")

    col4.metric("Avg Comments", f"{average_comments:.2f}")

    col5.metric("Topic Coverage", f"{topic_coverage:.1f}%")

    st.divider()


    # Distribution Charts

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("Sentiment Distribution")

        sentiment_counts = (
            df["sentiment"]
            .value_counts()
            .reset_index()
        )

        sentiment_counts.columns = ["Sentiment", "Count"]

        fig = px.pie(
            sentiment_counts,
            names="Sentiment",
            values="Count",
            hole=0.45,
            color="Sentiment",
            color_discrete_map=SENTIMENT_COLORS
        )

        st.plotly_chart(fig, use_container_width=True, key="overview_sentiment")


    with col2:

        st.subheader("Emotion Distribution")

        emotion_counts = (
            df["emotion"]
            .value_counts()
            .reset_index()
        )

        emotion_counts.columns = ["Emotion", "Count"]

        fig = px.bar(
            emotion_counts,
            x="Emotion",
            y="Count",
            color="Emotion",
            text_auto=True,
            color_discrete_map=EMOTION_COLORS
        )

        st.plotly_chart(fig, use_container_width=True, key="overview_emotion")


    st.divider()


    # Engagement Analysis

    st.subheader("Top 10 Posts by Reddit Score")

    top_posts = df.nlargest(10, "score")

    st.dataframe(
        top_posts[
            [
                "title",
                "score",
                "num_comments",
                "sentiment",
                "emotion"
            ]
        ],
        use_container_width=True,
        hide_index=True
    )


# ==============================
# Sentiment Tab
# ==============================

with sentiment_tab:

    st.header("Sentiment Analysis")

    st.caption("Sentiment predictions generated using RoBERTa.")

    # KPI Cards
    col1, col2, col3, col4 = st.columns(4)

    positive = (df["sentiment"] == "positive").sum()
    negative = (df["sentiment"] == "negative").sum()
    neutral = (df["sentiment"] == "neutral").sum()

    col1.metric("Positive Posts", positive)
    col2.metric("Negative Posts", negative)
    col3.metric("Neutral Posts", neutral)

    col4.metric(
        "Avg Confidence",
        f"{df['sentiment_score'].mean():.1%}"
    )

    st.divider()

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("Sentiment Breakdown")

        sentiment_counts = (
            df["sentiment"]
            .value_counts()
            .reset_index()
        )

        sentiment_counts.columns = ["Sentiment", "Count"]

        fig = px.bar(
            sentiment_counts,
            x="Sentiment",
            y="Count",
            color="Sentiment",
            text_auto=True,
            color_discrete_map={
                "positive": "#22C55E",
                "negative": "#EF4444",
                "neutral": "#94A3B8"
            }
        )

        st.plotly_chart(fig, use_container_width=True, key="sentiment_breakdown")

    with col2:

        st.subheader("Prediction Confidence")

        fig = px.histogram(
            df,
            x="sentiment_score",
            color="sentiment",
            nbins=20,
            barmode="overlay",
            opacity=0.7,
            labels={
                "sentiment_score": "Confidence Score"
            },
            color_discrete_map={
                "positive": "#22C55E",
                "negative": "#EF4444",
                "neutral": "#94A3B8"
            }
        )

        st.plotly_chart(fig, use_container_width=True, key="sentiment_confidence")

    st.divider()

    st.subheader("Explore Posts by Sentiment")

    selected_sentiment = st.selectbox(
        "Select Sentiment",
        ["All", "positive", "negative", "neutral"]
    )

    if selected_sentiment == "All":

        sentiment_df = df.copy()

    else:

        sentiment_df = df[
            df["sentiment"] == selected_sentiment
        ]

    st.write(f"Showing {len(sentiment_df)} posts")

    st.dataframe(
        sentiment_df[
            [
                "title",
                "sentiment",
                "sentiment_score",
                "score",
                "num_comments"
            ]
        ].sort_values(
            "sentiment_score",
            ascending=False
        ),
        use_container_width=True,
        hide_index=True
    )


# ==============================
# Emotion Tab
# ==============================

with emotion_tab:

    st.header("Emotion Analysis")

    st.caption(
        "Emotion predictions generated using DistilRoBERTa."
    )

    emotion_counts = (
        df["emotion"]
        .value_counts()
        .reset_index()
    )

    emotion_counts.columns = ["Emotion", "Count"]

    dominant_emotion = df["emotion"].mode().iloc[0]

    # KPI Cards
    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Dominant Emotion",
        dominant_emotion.title()
    )

    col2.metric(
        "Detected Emotions",
        df["emotion"].nunique()
    )

    col3.metric(
        "Non-Neutral Posts",
        (df["emotion"] != "neutral").sum()
    )

    col4.metric(
        "Avg Confidence",
        f"{df['emotion_score'].mean():.1%}"
    )

    st.divider()

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("Emotion Distribution")

        fig = px.bar(
            emotion_counts,
            x="Emotion",
            y="Count",
            color="Emotion",
            text_auto=True,
            color_discrete_map=EMOTION_COLORS
   )

        st.plotly_chart(fig, use_container_width=True, key="emotion_distribution")

    with col2:

        st.subheader("Emotion Confidence Distribution")

        fig = px.box(
            df,
            x="emotion",
            y="emotion_score",
            color="emotion",
            color_discrete_map=EMOTION_COLORS,
            labels={
                "emotion": "Emotion",
                "emotion_score": "Confidence Score"
            }
        )

        st.plotly_chart(fig, use_container_width=True, key="emotion_confidence")

    st.divider()

    st.subheader("Explore Posts by Emotion")

    emotion_options = ["All"] + sorted(
        df["emotion"].dropna().unique().tolist()
    )

    selected_emotion = st.selectbox(
        "Select Emotion",
        emotion_options
    )

    if selected_emotion == "All":

        emotion_df = df.copy()

    else:

        emotion_df = df[
            df["emotion"] == selected_emotion
        ]

    st.write(f"Showing {len(emotion_df)} posts")

    st.dataframe(
        emotion_df[
            [
                "title",
                "emotion",
                "emotion_score",
                "sentiment",
                "score",
                "num_comments"
            ]
        ].sort_values(
            "emotion_score",
            ascending=False
        ),
        use_container_width=True,
        hide_index=True
    )


# ==============================
# Topics Tab
# ==============================

with topic_tab:

    st.header("Topic Analysis")

    st.caption(
        "Semantic topic discovery powered by BERTopic."
    )

    # Separate classified and unclassified posts

    topic_df = df[df["topic_id"] != -1].copy()

    total_topics = topic_df["topic_id"].nunique()

    classified_count = len(topic_df)

    unclassified_count = (df["topic_id"] == -1).sum()

    coverage = classified_count / len(df) * 100

    # KPI Cards

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Discovered Topics", total_topics)

    col2.metric("Classified Posts", classified_count)

    col3.metric("Unclassified Posts", unclassified_count)

    col4.metric("Topic Coverage", f"{coverage:.1f}%")

    st.divider()

    if topic_df.empty:

        st.warning("No classified topics available.")

    else:

        # Topic Frequency

        st.subheader("Topic Distribution")

        topic_counts = (
            topic_df["topic_name"]
            .value_counts()
            .reset_index()
        )

        topic_counts.columns = ["Topic", "Count"]

        fig = px.bar(
            topic_counts,
            x="Count",
            y="Topic",
            orientation="h",
            color="Count",
            text_auto=True,
            color_continuous_scale="Blues"
        )

        fig.update_layout(
            yaxis={"categoryorder": "total ascending"},
            height=450,
            coloraxis_showscale=False
        )

        st.plotly_chart(
            fig,
            use_container_width=True,
            key="topic_distribution"
        )

        st.divider()

        # Topic Engagement

        st.subheader("Topic-wise Engagement")

        engagement = (
            topic_df.groupby("topic_name")
            .agg(
                post_count=("id", "count"),
                average_score=("score", "mean"),
                average_comments=("num_comments", "mean")
            )
            .round(2)
            .reset_index()
        )

        col1, col2 = st.columns(2)

        with col1:

            st.subheader("Average Score by Topic")

            fig = px.bar(
                engagement,
                x="average_score",
                y="topic_name",
                orientation="h",
                color="average_score",
                text_auto=True,
                color_continuous_scale="Viridis",
                labels={
                    "average_score": "Average Score",
                    "topic_name": "Topic"
                }
            )

            fig.update_layout(
                yaxis={"categoryorder": "total ascending"},
                height=450,
                coloraxis_showscale=False
            )

            st.plotly_chart(
                fig,
                use_container_width=True,
                key="topic_average_score"
            )

        with col2:

            st.subheader("Average Comments by Topic")

            fig = px.bar(
                engagement,
                x="average_comments",
                y="topic_name",
                orientation="h",
                color="average_comments",
                text_auto=True,
                color_continuous_scale="Purples",
                labels={
                    "average_comments": "Average Comments",
                    "topic_name": "Topic"
                }
            )

            fig.update_layout(
                yaxis={"categoryorder": "total ascending"},
                height=450,
                coloraxis_showscale=False
            )

            st.plotly_chart(
                fig,
                use_container_width=True,
                key="topic_average_comments"
            )

        st.dataframe(
            engagement.sort_values(
                "average_score",
                ascending=False
            ),
            use_container_width=True,
            hide_index=True
        )

        st.caption(
            "Engagement comparisons are descriptive. "
            "Topics with fewer posts may have unstable averages."
        )

        st.divider()

        # Topic-wise Sentiment

        st.subheader("Sentiment Distribution Across Topics")

        topic_sentiment = (
            topic_df.groupby(["topic_name", "sentiment"])
            .size()
            .reset_index(name="Count")
        )

        fig = px.bar(
            topic_sentiment,
            x="Count",
            y="topic_name",
            color="sentiment",
            orientation="h",
            barmode="stack",
            color_discrete_map={
                "positive": "#22C55E",
                "negative": "#EF4444",
                "neutral": "#94A3B8"
            },
            labels={
                "topic_name": "Topic",
                "sentiment": "Sentiment"
            }
        )

        fig.update_layout(height=450)

        st.plotly_chart(
            fig,
            use_container_width=True,
            key="topic_sentiment_distribution"
        )

    st.divider()

    # Topic-wise Post Exploration

    st.subheader("Explore Posts by Topic")

    topic_options = ["All"] + sorted(
        df["topic_name"].dropna().unique().tolist()
    )

    selected_topic = st.selectbox(
        "Select Topic",
        topic_options,
        key="topic_filter"
    )

    if selected_topic == "All":

        filtered_topics = df.copy()

    else:

        filtered_topics = df[
            df["topic_name"] == selected_topic
        ]

    st.write(f"Showing {len(filtered_topics)} posts")

    st.dataframe(
        filtered_topics[
            [
                "title",
                "topic_name",
                "sentiment",
                "emotion",
                "score",
                "num_comments"
            ]
        ].sort_values(
            "score",
            ascending=False
        ),
        use_container_width=True,
        hide_index=True
    )


# ==============================
# AI Insights Tab
# ==============================

with insights_tab:

    st.header("AI-Generated Insights")

    st.caption(
        "Intelligent analytical reports powered by Gemini AI."
    )

    st.info(
        "Insights are generated from aggregated NLP results "
        "using the cached Reddit dataset."
    )

    # KPI Cards

    col1, col2, col3 = st.columns(3)

    col1.metric("AI Model", "Gemini 3.5 Flash Lite")

    col2.metric("Analyzed Posts", len(full_df))

    col3.metric("Data Source", "Cached Reddit")

    st.divider()

    # Report Generation

    col1, col2 = st.columns(2)

    with col1:

        generate_clicked = st.button(
            "🔄 Generate New Insights",
            type="primary",
            key="generate_ai_insights"
        )

    with col2:

        if INSIGHTS_PATH.exists():

            updated_time = datetime.fromtimestamp(
                INSIGHTS_PATH.stat().st_mtime
            )

            st.caption(
                f"Last updated: "
                f"{updated_time.strftime('%d %b %Y, %I:%M %p')}"
            )

    if generate_clicked:

        try:

            with st.spinner(
                "Gemini is analyzing your dataset. Please wait..."
            ):

                context = build_context(full_df)

                prompt = build_insight_prompt(context)

                insights = generate_response(prompt)

                if not insights or not insights.strip():

                    raise ValueError(
                        "Gemini returned an empty response."
                    )

                INSIGHTS_PATH.write_text(
                    insights,
                    encoding="utf-8"
                )

            st.success("AI insights generated successfully!")

            st.rerun()

        except Exception:

            st.error(
                "Unable to generate insights. "
                "Please check your API configuration, "
                "internet connection or API quota."
            )

    st.divider()

    # Display Saved Report

    if INSIGHTS_PATH.exists():

        report = INSIGHTS_PATH.read_text(
            encoding="utf-8"
        )

        st.download_button(
            label="📥 Download AI Report",
            data=report,
            file_name="social_pulse_ai_report.md",
            mime="text/markdown",
            key="download_ai_report"
        )

        st.subheader("Social Media Intelligence Report")

        st.markdown(report)

    else:

        st.warning(
            "No AI report available. "
            "Click Generate New Insights to create one."
        )

    st.divider()

    st.caption(
        "AI-generated interpretations may contain errors. "
        "Verify numerical claims against the dashboard statistics."
    )
    st.caption(
    "AI reports analyze the complete dataset "
    "and are independent of sidebar filters."
)

# ==============================
# Application Footer
# ==============================

st.divider()

st.markdown(
    """
    <div style="text-align: center; color: #94A3B8; padding: 15px;">
        <b>Social Pulse AI</b> | Version 1.0<br>
        Powered by Machine Learning, NLP and Generative AI<br>
        Developed by Harshit Saini
    </div>
    """,
    unsafe_allow_html=True
)