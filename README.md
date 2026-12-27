# AI-Document-Intelligence-RAG
AI-powered document question-answering system using RAG.
# 🤖 AI RAG Assistant

Chat with your PDF, DOCX and TXT files. Runs locally, no API key needed.

## How it works
```mermaid
flowchart LR
  A[Documents] --> B[Chunking] --> C[FAISS + TF-IDF]
  Q[Question] --> I[Intent network] --> C --> R[Cross-encoder rerank] --> G[FLAN-T5] --> Ans[Answer + sources]
```

| Area | Used for | Tools |
|---|---|---|
| Deep learning | embeddings, reranking, generation | sentence-transformers, transformers |
| Deep learning (trained here) | small talk vs question | PyTorch |
| Machine learning | keyword search, topic clusters, 2D map | scikit-learn |
| Vector search | similarity index | FAISS |
| Data and UI | tables, charts, web app | NumPy, pandas, Plotly, Streamlit |

## Run
Needs Python 3.10+. The first run downloads the models (about 1.2 GB).
```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

## Evaluate and test
```bash
python evaluate.py             # Hit Rate@3 and MRR
python -m pytest
```

## Limitations
- FLAN-T5 is small, so answers are short and can be wrong. Check the sources.
- Input to the generator is cut at 512 tokens.
- The intent network learns from only 24 examples.
- Scanned PDFs are not supported.

## Ideas to extend
OCR, a persistent vector database, a larger LLM, a bigger evaluation set.
