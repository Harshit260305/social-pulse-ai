from bertopic import BERTopic
from sentence_transformers import SentenceTransformer
from umap import UMAP
from hdbscan import HDBSCAN
from sklearn.feature_extraction.text import (
    CountVectorizer,
    ENGLISH_STOP_WORDS
)


def load_topic_model():

    sentence_model = SentenceTransformer("all-MiniLM-L6-v2")

    umap_model = UMAP(
        n_neighbors=15,
        n_components=5,
        min_dist=0.0,
        metric="cosine",
        random_state=42
    )

    hdbscan_model = HDBSCAN(
        min_cluster_size=5,
        metric="euclidean",
        min_samples=2
    )

    custom_stopwords = list(
        ENGLISH_STOP_WORDS.union({"removed", "deleted"})
    )

    vectorizer_model = CountVectorizer(
        stop_words=custom_stopwords,
        ngram_range=(1, 2)
    )

    topic_model = BERTopic(
        embedding_model=sentence_model,
        umap_model=umap_model,
        hdbscan_model=hdbscan_model,
        vectorizer_model=vectorizer_model
    )

    return topic_model