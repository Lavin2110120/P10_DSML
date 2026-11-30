"""Agent SQL LangChain connecté à la base PostgreSQL nba_db (schéma `nba`).

- Lecture seule garantie (garde-fou SQLAlchemy : seules les requêtes
  SELECT / WITH...SELECT passent, les requêtes multiples sont bloquées).
- Few-shot structuré + résumé dynamique du schéma injecté dans le prompt.
- `ask()` retourne la réponse ET les requêtes SQL exécutées (utile pour
  l'évaluation RAGAS de l'étape suivante du CDC).

Usage (depuis la racine du projet) :
    python database/sql-tool.py                      # 3 questions de démo
    python database/sql-tool.py -q "Combien de joueurs ?"
    python database/sql-tool.py -i                   # mode interactif
    make sql                                         # idem (démo)
"""
from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path

# --- Adaptation : le script vit dans database/, la racine est parents[1] ---
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:          # permet d'importer src.* plus tard si besoin
    sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv
from langchain.agents import AgentExecutor, create_react_agent
from langchain_community.agent_toolkits import SQLDatabaseToolkit
from langchain_community.utilities import SQLDatabase
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.prompts import (
    ChatPromptTemplate,
    FewShotChatMessagePromptTemplate,
    MessagesPlaceholder,
)
from langchain_mistralai import ChatMistralAI
from sqlalchemy import create_engine, event, text

SCHEMA = "nba"
TABLES = ["teams", "players", "stats", "matches", "seasons", "reports"]

# ---------------------------------------------------------------------------
# Garde-fou "lecture seule" au niveau du moteur SQLAlchemy
# ---------------------------------------------------------------------------
_WRITE_KEYWORDS = re.compile(
    r"\b(insert|update|delete|drop|alter|create|truncate|grant|revoke|merge)\b",
    re.IGNORECASE,
)


def _install_read_only_guard(engine) -> None:
    """Bloque toute requête qui n'est pas un SELECT / WITH...SELECT."""

    @event.listens_for(engine, "before_cursor_execute")
    def _guard(conn, cursor, statement, parameters, context, executemany):
        core = statement.strip().rstrip(";").strip()
        if ";" in core:  # psycopg2 accepte les multi-statements : on les refuse
            raise RuntimeError(f"[sql-tool] Requêtes multiples interdites : {statement[:100]}")
        head = core.split(None, 1)[0].lower() if core else ""
        if head == "select":
            return
        if head == "with" and not _WRITE_KEYWORDS.search(core):
            return
        raise RuntimeError(
            f"[sql-tool] Lecture seule : seules les requêtes SELECT sont autorisées (reçu : {head!r})"
        )


# ---------------------------------------------------------------------------
# Construction des composants
# ---------------------------------------------------------------------------
def _build_llm(model: str) -> ChatMistralAI:
    api_key = os.getenv("MISTRAL_API_KEY")
    if not api_key:
        raise SystemExit("❌ MISTRAL_API_KEY manquant dans .env")
    return ChatMistralAI(model=model, api_key=api_key, temperature=0.0, max_retries=2)


def _schema_summary(engine) -> str:
    """Résumé textuel du schéma (tables + colonnes) injecté dans le prompt."""
    query = text(
        """
        SELECT table_name, column_name, data_type
        FROM information_schema.columns
        WHERE table_schema = :schema
        ORDER BY table_name, ordinal_position
        """
    )
    by_table: dict[str, list[str]] = {}
    with engine.connect() as conn:
        for table, col, dtype in conn.execute(query, {"schema": SCHEMA}):
            by_table.setdefault(table, []).append(f"{col} {dtype}")
    if not by_table:
        return "(aucune table trouvée dans le schéma nba)"
    return "\n".join(f"- {SCHEMA}.{t} ({', '.join(cols)})" for t, cols in sorted(by_table.items()))


SYSTEM_TEMPLATE = """Tu es un analyste de données SQL expert, connecté à une base PostgreSQL 'nba_db'.
Toutes les tables vivent dans le schéma '{schema}' : qualifie-les toujours (ex. nba.teams).

RÈGLES STRICTES :
1. LECTURE SEULE : n'utilise jamais INSERT, UPDATE, DELETE, DROP, ALTER, CREATE ou TRUNCATE.
2. Avant d'écrire une requête sur une table, inspecte ses colonnes avec l'outil sql_db_schema (ex. Action Input: stats).
3. Ajoute toujours LIMIT 100, sauf pour un agrégat global (COUNT, SUM, AVG...).
4. En cas de doute sur la syntaxe, valide ta requête avec sql_db_query_checker avant sql_db_query.
5. Réponds en français, de façon concise, en citant les chiffres obtenus.

Outils disponibles : {tool_names}
{tools}

Résumé du schéma (schéma '{schema}') :
{schema_summary}
"""


FEW_SHOT_EXAMPLES = [
    {
        "input": "Combien d'équipes sont enregistrées dans la base ?",
        "query": (
            "Thought: Je compte les lignes de nba.teams.\n"
            "Action: sql_db_query\n"
            "Action Input: SELECT count(*) AS nb_equipes FROM nba.teams;\n"
            "Observation: [(30,)]\n"
            "Thought: La base contient 30 équipes.\n"
            "Final Answer: Il y a 30 équipes enregistrées dans nba.teams."
        ),
    },
    {
        "input": "Montre-moi 5 joueurs de la base.",
        "query": (
            "Thought: Je récupère 5 lignes de nba.players.\n"
            "Action: sql_db_query\n"
            "Action Input: SELECT * FROM nba.players LIMIT 5;\n"
            "Observation: [(...)]\n"
            "Thought: J'ai 5 joueurs à présenter.\n"
            "Final Answer: Voici 5 joueurs de la base : ..."
        ),
    },
    {
        "input": "Combien de lignes contient chaque table principale ?",
        "query": (
            "Thought: Je compte les lignes de teams, players et stats avec un UNION ALL.\n"
            "Action: sql_db_query\n"
            "Action Input: SELECT 'teams' AS table_name, count(*) AS n FROM nba.teams "
            "UNION ALL SELECT 'players', count(*) FROM nba.players "
            "UNION ALL SELECT 'stats', count(*) FROM nba.stats;\n"
            "Observation: [('teams', 30), ('players', 569), ('stats', 569)]\n"
            "Thought: J'ai les trois compteurs.\n"
            "Final Answer: teams = 30, players = 569, stats = 569 lignes."
        ),
    },
]


def _build_prompt(schema_summary: str) -> ChatPromptTemplate:
    example_prompt = ChatPromptTemplate.from_messages(
        [("human", "{input}"), ("ai", "{query}")]
    )
    few_shot = FewShotChatMessagePromptTemplate(
        example_prompt=example_prompt, examples=FEW_SHOT_EXAMPLES
    )
    return ChatPromptTemplate.from_messages(
        [
            ("system", SYSTEM_TEMPLATE),
            few_shot,
            ("human", "{input}"),
            # create_react_agent (ReAct text format) produit un scratchpad str;
            # MessagesPlaceholder exige au contraire une liste de BaseMessage.
            ("human", "{agent_scratchpad}"),
        ]
    ).partial(schema=SCHEMA, schema_summary=schema_summary)


class SQLCapture(BaseCallbackHandler):
    """Capture les requêtes envoyées à l'outil sql_db_query (pour l'évaluation)."""

    def __init__(self) -> None:
        self.queries: list[str] = []

    def on_tool_start(self, serialized, input_str, *, run_id, **kwargs) -> None:
        if kwargs.get("name") == "sql_db_query":
            self.queries.append(str(input_str).strip())


class NBASQLAgent:
    """Agent ReAct + toolkit SQL, lecture seule, sur le schéma nba de nba_db."""

    def __init__(self, model: str | None = None, verbose: bool = False, max_iterations: int = 6):
        load_dotenv(ROOT / ".env")
        url = os.getenv("DATABASE_URL")
        if not url:
            raise SystemExit("❌ DATABASE_URL manquant dans .env")

        self.llm = _build_llm(model or os.getenv("MISTRAL_MODEL", "mistral-large-latest"))
        self.engine = create_engine(url, pool_pre_ping=True)
        _install_read_only_guard(self.engine)

        self.db = SQLDatabase(
            self.engine,
            schema=SCHEMA,
            include_tables=TABLES,
            sample_rows_in_table_info=2,
        )
        toolkit = SQLDatabaseToolkit(db=self.db, llm=self.llm)
        self.tools = toolkit.get_tools()

        prompt = _build_prompt(_schema_summary(self.engine))
        agent_runnable = create_react_agent(
            llm=self.llm, tools=self.tools, prompt=prompt
        )
        self.executor = AgentExecutor.from_agent_and_tools(
            agent=agent_runnable,
            tools=self.tools,
            verbose=verbose,
            handle_parsing_errors=True,
            max_iterations=max_iterations,
            max_execution_time=90,
            early_stopping_method="force",
        )

    def ask(self, question: str) -> dict:
        """Pose une question en langage naturel.

        Retourne {"question", "answer", "sql_queries"} — sql_queries sert
        à tracer/évaluer les requêtes générées par le LLM.
        """
        capture = SQLCapture()
        result = self.executor.invoke({"input": question}, config={"callbacks": [capture]})
        return {
            "question": question,
            "answer": result.get("output", ""),
            "sql_queries": list(capture.queries),
        }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
DEMO_QUESTIONS = [
    "Combien d'équipes, de joueurs et de lignes de statistiques sont enregistrés ?",
    "Quelles sont les colonnes de la table nba.stats ?",
    "Montre-moi 3 équipes.",
]


def _print_result(r: dict) -> None:
    print("=" * 70)
    print(f"❓ {r['question']}")
    print(f"💬 {r['answer']}")
    if r["sql_queries"]:
        print("🗄️ SQL exécuté :")
        for i, q in enumerate(r["sql_queries"], 1):
            print(f"   {i}. {q}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Agent SQL NBA (lecture seule)")
    parser.add_argument("-q", "--question", action="append", help="Question à poser (répétable)")
    parser.add_argument("-i", "--interactive", action="store_true", help="Mode interactif")
    parser.add_argument("-v", "--verbose", action="store_true", help="Trace LangChain détaillée")
    parser.add_argument("--model", default=None, help="Modèle Mistral (défaut: MISTRAL_MODEL ou mistral-large-latest)")
    args = parser.parse_args()

    agent = NBASQLAgent(model=args.model, verbose=args.verbose)

    if args.question:
        for q in args.question:
            _print_result(agent.ask(q))
    elif args.interactive:
        print("Mode interactif — 'exit' pour quitter.")
        while True:
            try:
                q = input("\nQuestion > ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if q.lower() in {"exit", "quit", "q", ""}:
                break
            _print_result(agent.ask(q))
    else:
        for q in DEMO_QUESTIONS:
            _print_result(agent.ask(q))


if __name__ == "__main__":
    main()