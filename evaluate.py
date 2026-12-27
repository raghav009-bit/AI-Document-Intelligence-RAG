"""Measure retrieval quality: Hit Rate@3 and Mean Reciprocal Rank."""
import numpy as np
import pandas as pd

from rag.ingest import chunk_text
from rag.retriever import HybridRetriever

with open("data/sample.txt", "rb") as f:
    chunks = chunk_text(f.read().decode(), "sample.txt", size=40, overlap=10)
retriever = HybridRetriever().fit(chunks)

ranks = []
for row in pd.read_csv("data/eval.csv").itertuples():
    results = retriever.search(row.question, k=3)
    ranks.append(next((1 / i for i, r in enumerate(results, 1)
                       if row.keyword.lower() in r["text"].lower()), 0))

print(f"Hit Rate@3: {np.mean([r > 0 for r in ranks]):.2f}")
print(f"MRR:        {np.mean(ranks):.2f}")
