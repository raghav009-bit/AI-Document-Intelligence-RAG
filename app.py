import io

import plotly.express as px
import streamlit as st

from rag.analytics import topic_map
from rag.generator import NOT_FOUND, Generator
from rag.ingest import chunk_text, read_file
from rag.intent import IntentClassifier
from rag.retriever import HybridRetriever

st.set_page_config(page_title="RAG Assistant", page_icon="🤖", layout="wide")
st.title("🤖 AI RAG Assistant")


@st.cache_resource
def load_models():
    retriever = HybridRetriever()
    return retriever.embedder, retriever.reranker, Generator(), IntentClassifier(retriever.embedder)


files = st.sidebar.file_uploader("Upload documents", type=["pdf", "docx", "txt"],
                                 accept_multiple_files=True)
if not files:
    st.info("Upload at least one document to begin.")
    st.stop()

embedder, reranker, generator, intent = load_models()

key = tuple(f.file_id for f in files)
if st.session_state.get("key") != key:
    chunks = []
    for f in files:
        chunks += chunk_text(read_file(f.name, io.BytesIO(f.getvalue())), f.name)
    if not chunks:
        st.error("No readable text found. Scanned PDFs need OCR first.")
        st.stop()
    retriever = HybridRetriever.__new__(HybridRetriever)  # reuse cached models
    retriever.embedder, retriever.reranker = embedder, reranker
    st.session_state.update(key=key, retriever=retriever.fit(chunks), history=[])

retriever = st.session_state.retriever
chat, insights = st.tabs(["Chat", "Insights"])

with chat:
    question = st.chat_input("Ask about your documents")
    if question:
        sources = []
        if intent.is_small_talk(question):
            reply = "Hello! Ask me anything about your documents."
        else:
            sources = retriever.search(question)
            if sources[0]["score"] < -5:  # weak match: do not guess
                reply, sources = NOT_FOUND, []
            else:
                reply = generator.answer(question, sources)
        st.session_state.history.append((question, reply, sources))

    for q, a, sources in st.session_state.history:
        st.chat_message("user").write(q)
        with st.chat_message("assistant"):
            st.write(a)
            for s in sources:
                with st.expander(f"{s['source']} (score {s['score']:.2f})"):
                    st.write(s["text"])

with insights:
    df = topic_map(retriever.embeddings, retriever.chunks)
    st.metric("Chunks indexed", len(df))
    st.plotly_chart(px.scatter(df, x="x", y="y", color="topic", hover_data=["source"]))
