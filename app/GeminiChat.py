"""Application Streamlit RAG avec routage vers les statistiques SQL NBA."""
from __future__ import annotations

import json
import logging
import re
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

_LOG = logging.getLogger(__name__)

from src.observability import configure_logfire, set_span_attributes, span

# Questions chiffrées / statistiques dirigées vers SQLite; les demandes narratives
# (histoire, opinions, explications de forum) conservent la voie RAG.
_STATISTICAL_QUESTION = re.compile(
    r"\b(?:combien|nombre|total|moyenne|maximum|minimum|meilleur(?:s)?|"
    r"plus de|moins de|points?|rebonds?|passes?|matchs?|victoires?|"
    r"statistiques?|stats?|classement|top\s*\d+|pourcentage|score|"
    r"saison\s+\d{4}\s*[-–/]\s*\d{2,4})\b|\b\d+\s*(?:points?|matchs?)\b",
    re.IGNORECASE,
)

from database.sql_tool import build_nba_sql_tool

sql_tool = build_nba_sql_tool()
answer = sql_tool.invoke({"question": question})

def is_statistical_question(question: str) -> bool:
    """Heuristic routing, deliberately lightweight and safe for offline use."""
    return bool(_STATISTICAL_QUESTION.search(question or ""))


def _synthesize_sql_answer(question: str, sql_result: dict[str, Any], client: Any | None = None) -> Any:
    """Explain SQL rows concisely in French; retain the SQL agent's answer on failure."""
    fallback = sql_result.get("answer", "")
    if client is None:
        try:
            from src.llm.gemini_client import GeminiClient

            client = GeminiClient()
        except Exception as exc:
            _LOG.info("Gemini synthesis unavailable; keeping SQL answer (%s)", type(exc).__name__)
            return fallback

    generate = getattr(client, "generate_content", None)
    if not callable(generate):
        return fallback

    prompt = (
        "Réponds en français à la question d'un entraîneur de basketball. "
        "Formule une réponse claire, concise et directement utile au terrain, en "
        "reprenant les valeurs et unités pertinentes. Appuie-toi uniquement sur "
        "les résultats SQL ci-dessous ; n'invente aucune conclusion. N'inclus pas de SQL.\n"
        f"Question : {question}\n"
        f"Réponse SQL existante : {fallback}\n"
        f"Résultats SQL (référence factuelle) : {json.dumps(sql_result.get('rows', []), ensure_ascii=False, default=str)}"
    )
    try:
        with span("sql.synthesize"):
            try:
                response = generate(
                    prompt,
                    system_prompt="Tu es un assistant d'analyse basketball pour entraîneurs. Réponds avec précision et concision.",
                    temperature=0.2,
                )
            except TypeError:
                # Support legacy/injected clients that accept only a prompt.
                response = generate(prompt)
            answer = str(response or "").strip()
            answer = re.sub(r"^```(?:\w+)?\s*|\s*```$", "", answer, flags=re.IGNORECASE).strip()
            return answer or fallback
    except Exception as exc:
        _LOG.info("SQL answer synthesis failed; keeping SQL answer (%s)", type(exc).__name__)
        return fallback


def _route_question_impl(
    question: str,
    *,
    vector_store: Any,
    sql_agent: Any | None = None,
    top_k: int | None = None,
    min_score: float | None = None,
    rag_fn: Any | None = None,
    llm_client: Any | None = None,
) -> dict[str, Any]:
    """Return SQL results for usable statistical answers; otherwise use RAG."""
    if is_statistical_question(question) and sql_agent is not None:
        try:
            # Le SQL et le nombre de lignes sont ajoutés au span après l'appel.
            with span("rag.sql_execute") as sql_span:
                sql_result = sql_agent.ask(question)
                set_span_attributes(
                    sql_span,
                    sql=sql_result.get("sql_generated") or sql_result.get("sql", ""),
                    row_count=len(sql_result.get("rows") or []),
                )
        except Exception as exc:  # fail closed to established RAG pathway
            _LOG.warning("SQL routing failed; falling back to RAG: %s", exc)
            sql_result = {"error": f"{type(exc).__name__}: {exc}", "rows": []}
        if not sql_result.get("error") and sql_result.get("rows"):
            # Reuse the SQL agent's initialized LLM when possible; the original SQL
            # query and rows stay untouched for the UI expander and audit trail.
            client = llm_client or getattr(sql_agent, "client", None)
            answer = _synthesize_sql_answer(question, sql_result, client=client)
            return {"route": "sql", "sql_result": sql_result, "answer": answer}
    if rag_fn is None:
        from src.llm.structured_rag import generate_structured_answer
        rag_fn = generate_structured_answer
    answer = rag_fn(question, vector_store=vector_store, top_k=top_k, min_score=min_score)
    return {"route": "rag", "rag_answer": answer, "answer": answer.answer}



def route_question(
    question: str,
    *,
    vector_store: Any,
    sql_agent: Any | None = None,
    top_k: int | None = None,
    min_score: float | None = None,
    rag_fn: Any | None = None,
    llm_client: Any | None = None,
) -> dict[str, Any]:
    """Trace le routage SQL/RAG sans modifier la signature publique."""
    route = "sql" if is_statistical_question(question) and sql_agent is not None else "rag"
    with span("rag.route_question", route=route) as active_span:
        result = _route_question_impl(
            question, vector_store=vector_store, sql_agent=sql_agent,
            top_k=top_k, min_score=min_score, rag_fn=rag_fn, llm_client=llm_client,
        )
        set_span_attributes(active_span, route=result.get("route", route))
        return result

def init_rag():
    from src.rag.vector_store import VectorStoreManager
    vsm = VectorStoreManager()
    vsm.load()
    return vsm


def init_sql():
    try:
        from database.sql_tool import NBASQLAgent
    except ImportError:
        from sql_tool import NBASQLAgent
    return NBASQLAgent()


def main():
    """Run the backwards-compatible Streamlit chat interface."""
    configure_logfire()
    import streamlit as st
    from src import config

    st.set_page_config(page_title="Assistant RAG NBA", page_icon="🏀", layout="wide")
    st.title("🏀 Assistant RAG - Analyse NBA & Forums")
    try:
        vsm = init_rag()
        st.sidebar.success("Index FAISS connecté ✅ (embeddings configurés)")
    except Exception as exc:
        st.sidebar.error(f"Erreur d'initialisation : {exc}")
        st.stop()

    try:
        sql_agent = init_sql()
    except Exception as exc:
        _LOG.warning("Outil SQL indisponible; routage RAG seul: %s", exc)
        sql_agent = None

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
                with span("rag.chat_turn"):
                    result = route_question(
                        prompt, vector_store=vsm, sql_agent=sql_agent,
                        top_k=int(top_k), min_score=float(min_score),
                    )
            if result["route"] == "sql":
                st.markdown(result["answer"])
                st.caption("📊 Réponse calculée depuis la base de statistiques NBA")
                sql_result = result["sql_result"]
                with st.expander("Détails de la requête SQL"):
                    st.code(sql_result.get("sql_generated") or sql_result.get("sql", ""), language="sql")
                    rows = sql_result.get("rows", [])
                    if rows:
                        rows_text = "\n".join(
                            "\n".join(f"{key}: {value}" for key, value in row.items())
                            if isinstance(row, dict) else str(row)
                            for row in rows
                        )
                        st.text(rows_text)
                    else:
                        st.text("Aucune ligne retournée.")
            else:
                answer = result["rag_answer"]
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
        st.session_state.messages.append({"role": "assistant", "content": result["answer"]})


if __name__ == "__main__":
    main()
