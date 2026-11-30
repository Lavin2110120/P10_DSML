"""Application Streamlit de chat RAG avec Gemini et validation Pydantic."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import SEARCH_K
from src.rag.vector_store import VectorStoreManager
from src.llm.structured_rag import SYSTEM_PROMPT, _source_chunks, create_llm_client
from src.models import RAGAnswer
import streamlit as st

st.set_page_config(page_title="Assistant RAG NBA", page_icon="🏀", layout="wide")

@st.cache_resource
def init_rag():
    vsm = VectorStoreManager()
    vsm.load()
    client = create_llm_client()
    return vsm, client

st.title("🏀 Assistant RAG - Analyse NBA & Forums")
try:
    vsm, client = init_rag()
    st.sidebar.success("Index FAISS connecté ✅ (embeddings configurés)")
except Exception as e:
    st.sidebar.error(f"Erreur d'initialisation : {e}")
    st.stop()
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
            docs = vsm.search(prompt, top_k=SEARCH_K)
            context = "\n\n---\n\n".join(d.get("text") or d.get("content") or d.get("page_content") or "" for d in docs)
            message = f"Question : {prompt}\n\nContexte :\n{context}"
            placeholder = st.empty()
            full_answer = ""
            for chunk in client.stream_content(message, system_prompt=SYSTEM_PROMPT):
                full_answer += chunk
                placeholder.markdown(full_answer + "▌")
            placeholder.markdown(full_answer)
            sources = _source_chunks(docs)
            grounded = bool(context.strip() and sources)
            answer = RAGAnswer(
                answer=full_answer or "Je ne dispose pas d'informations suffisantes dans le contexte.",
                sources=sources,
                grounded=grounded,
                abstained=not grounded,
            )
            with st.expander("Sources consultées"):
                for idx, doc in enumerate(answer.sources, 1):
                    st.write(f"**Source {idx} :** {doc.source or doc.metadata.get('source', 'Inconnue')}")
                    st.caption(doc.text[:300] + "...")
    st.session_state.messages.append({"role": "assistant", "content": answer.answer})