"""Hybrid search: dense (DL + FAISS) and sparse (TF-IDF), then neural reranking."""
import faiss
import numpy as np
from sentence_transformers import CrossEncoder, SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel


class HybridRetriever:
    def __init__(self):
        self.embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
        self.reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

    def fit(self, chunks: list[dict]):
        if not chunks:
            raise ValueError("No text found in the documents")
        self.chunks = chunks
        texts = [c["text"] for c in chunks]
        self.embeddings = self.embedder.encode(texts, normalize_embeddings=True).astype("float32")
        self.index = faiss.IndexFlatIP(self.embeddings.shape[1])
        self.index.add(self.embeddings)
        self.tfidf = TfidfVectorizer()
        self.matrix = self.tfidf.fit_transform(texts)
        return self

    def search(self, query: str, k: int = 3, pool: int = 10) -> list[dict]:
        pool = min(pool, len(self.chunks))
        q = self.embedder.encode([query], normalize_embeddings=True).astype("float32")
        dense = self.index.search(q, pool)[1][0]
        sparse_scores = linear_kernel(self.tfidf.transform([query]), self.matrix)[0]
        sparse = np.argsort(sparse_scores)[::-1][:pool]

        fused: dict[int, float] = {}  # reciprocal rank fusion
        for ranking in (dense, sparse):
            for rank, i in enumerate(ranking):
                fused[int(i)] = fused.get(int(i), 0) + 1 / (60 + rank)
        candidates = sorted(fused, key=fused.get, reverse=True)[:pool]

        scores = self.reranker.predict([(query, self.chunks[i]["text"]) for i in candidates])
        best = sorted(zip(candidates, scores), key=lambda x: x[1], reverse=True)[:k]
        return [{**self.chunks[i], "score": float(s)} for i, s in best]
