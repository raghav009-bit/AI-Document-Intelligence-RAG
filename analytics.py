"""Unsupervised ML: cluster chunks into topics and project them to 2D."""
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA


def topic_map(embeddings, chunks: list[dict], n_topics: int = 4) -> pd.DataFrame:
    df = pd.DataFrame(chunks)
    if len(df) < 2:
        return df.assign(x=0.0, y=0.0, topic="0")
    xy = PCA(n_components=2).fit_transform(embeddings)
    model = KMeans(n_clusters=min(n_topics, len(df)), n_init=10, random_state=42)
    return df.assign(x=xy[:, 0], y=xy[:, 1], topic=model.fit_predict(embeddings).astype(str))
