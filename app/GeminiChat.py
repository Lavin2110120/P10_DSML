"""Application Streamlit de chat RAG avec réponses Pydantic structurées."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import streamlit as st

from src import config
from src.rag.vector_store import VectorStoreManager
from src.llm.structured_rag import generate_structured_answer

st.set_page_config(page_title="Assistant RAG NBA", page_icon="🏀", layout="wide")


@st.cache_resource
def init_rag():
    vsm = VectorStoreManager()
    vsm.load()
    return vsm


st.title("🏀 Assistant RAG - Analyse NBA & Forums")
try:
    vsm = init_rag()
    st.sidebar.success("Index FAISS connecté ✅ (embeddings configurés)")
except Exception as exc:
    st.sidebar.error(f"Erreur d'initialisation : {exc}")
    st.stop()

top_k = st.sidebar.number_input("Nombre de sources (top_k)", min_value=1, max_value=20, value=int(config.SEARCH_K), step=1)
minimum = getattr(config, "MIN_SIMILARITY_SCORE", None)
if minimum is None:
    min_score = st.sidebar.number_input("Similarité minimale", min_value=-1.0, max_value=1.0, value=0.0, step=0.05)
else:
    min_score = st.sidebar.number_input("Similarité minimale", min_value=-1.0, max_value=1.0, value=float(minimum), step=0.05)

if "messages" not in st.session_state:
    st.session_state.messages = []
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if prompt := st.chat_input("Posez votre question..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    with st.chat_message("assistant"):
        with st.spinner("Recherche et génération..."):
            answer = generate_structured_answer(
                prompt, vector_store=vsm, top_k=int(top_k), min_score=float(min_score)
            )
        if answer.abstained:
            st.info(f"⛔ **Réponse non étayée** — {answer.answer}")
        else:
            st.markdown(answer.answer)
            st.caption("✅ Réponse appuyée par les sources récupérées")
            with st.expander("Sources consultées"):
                for idx, doc in enumerate(answer.sources, 1):
                    source_name = doc.source or doc.metadata.get("source", "Inconnue")
                    score = getattr(doc, "score", None)
                    score_label = f" · similarité {float(score):.3f}" if score is not None else ""
                    st.write(f"**Source {idx} :** {source_name}{score_label}")
                    st.caption(doc.text[:300] + ("..." if len(doc.text) > 300 else ""))
    st.session_state.messages.append({"role": "assistant", "content": answer.answer})
