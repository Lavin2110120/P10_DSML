"""Agent SQL NBA SQLite en lecture seule avec génération, validation et traçabilité."""
from __future__ import annotations
import argparse
import json
import logging
import re
import sqlite3
import sys
from pathlib import Path
from typing import Any
from urllib.parse import quote
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
try:
    from src import config
    from src.ssl_bypass import apply_ssl_bypass
    apply_ssl_bypass()
except (ImportError, AttributeError):
    class _Config:
        DATABASE_URL = str(ROOT / "data/processed/nba.db")
        DATABASE_PATH = Path(DATABASE_URL)
        SQL_MAX_LIMIT = 1000
        SQL_GEMINI_MODEL = "gemini-2.0-flash"
    config = _Config()

logger = logging.getLogger(__name__)
ALLOWED_TABLES = {"teams", "seasons", "players", "matches", "stats", "reports"}
FEW_SHOT_EXAMPLES = [
    ("Combien de joueurs sont enregistrés ?", "SELECT count(*) AS nb_joueurs FROM players"),
    ("Quels sont les 5 meilleurs joueurs en points pour une saison donnée ?", "SELECT p.name, t.team_code, se.label, s.points FROM stats s JOIN players p ON p.player_id=s.player_id JOIN teams t ON t.team_id=s.team_id JOIN seasons se ON se.season_id=s.season_id ORDER BY s.points DESC LIMIT 5"),
    ("Nombre de joueurs par équipe et saison", "SELECT se.label, t.team_code, count(DISTINCT p.player_id) AS nb_joueurs FROM stats s JOIN players p ON p.player_id=s.player_id JOIN teams t ON t.team_id=s.team_id JOIN seasons se ON se.season_id=s.season_id GROUP BY se.label, t.team_code ORDER BY nb_joueurs DESC LIMIT 30"),
    ("Moyenne des points par saison", "SELECT se.label, round(avg(s.points), 2) AS moyenne_points FROM stats s JOIN seasons se ON se.season_id=s.season_id GROUP BY se.label ORDER BY se.label LIMIT 20"),
    ("Joueurs qui ont joué au moins 70 matchs dans une saison", "SELECT p.name, se.label, s.games_played FROM stats s JOIN players p ON p.player_id=s.player_id JOIN seasons se ON se.season_id=s.season_id WHERE s.games_played >= 70 ORDER BY s.games_played DESC LIMIT 100"),
]
_FORBIDDEN = re.compile(r"\b(?:insert|update|delete|drop|alter|truncate|create|grant|revoke|replace|merge|copy|call|execute|do|vacuum|attach|detach|pragma|into|load_extension)\b", re.I)
_COMMENT_OR_STRING = re.compile(r"--[^\n]*|/\*[\s\S]*?\*/|'(?:''|[^'])*'|\"(?:\"\"|[^\"])*\"")


def _tables_in_sql(sql: str) -> set[str]:
    # SQL subset guard: table names following FROM/JOIN; CTE names are separately allowed as CTEs.
    ctes = set(re.findall(r"(?is)(?:\bwith\s+|,)\s*([A-Za-z_]\w*)\s+as\s*\(", sql))
    found = set(re.findall(r"(?is)\b(?:from|join)\s+([\w.\"`\[\]]+)", sql))
    names = set()
    for value in found:
        name = value.rsplit(".", 1)[-1].strip('"`[]').lower()
        if name not in ctes:
            names.add(name)
    return names


def validate_sql(sql: str, max_limit: int | None = None) -> str:
    """N'accepte que SELECT/WITH, une instruction, sans commentaire, tables approuvées."""
    if not isinstance(sql, str) or not sql.strip():
        raise ValueError("Requête SQL vide.")
    cap = int(max_limit if max_limit is not None else getattr(config, "SQL_MAX_LIMIT", 1000))
    if cap < 1:
        raise ValueError("SQL_MAX_LIMIT doit être supérieur à zéro.")
    core = sql.strip()
    if any(token in core for token in ("--", "/*", "*/")):
        raise ValueError("Les commentaires SQL ne sont pas autorisés.")
    if core.endswith(";"):
        core = core[:-1].rstrip()
    if ";" in core:
        raise ValueError("Une seule instruction SQL est autorisée.")
    lexical = _COMMENT_OR_STRING.sub(lambda match: " " * len(match.group(0)), core)
    if _FORBIDDEN.search(lexical):
        raise ValueError("Mot-clé SQL interdit en lecture seule.")
    if not re.match(r"(?is)^\s*(select|with)\b", lexical) or not re.search(r"(?is)\bselect\b", lexical):
        raise ValueError("Seules les requêtes SELECT ou WITH ... SELECT sont permises.")
    if re.search(r"(?is)\bwith\s+recursive\b", lexical):
        raise ValueError("WITH RECURSIVE n'est pas autorisé.")
    if re.search(r"(?is)\b(?:randomblob|readfile|writefile|load_extension)\s*\(", lexical):
        raise ValueError("Fonction SQLite à risque interdite.")
    tables = _tables_in_sql(lexical)
    blocked = tables - ALLOWED_TABLES
    if blocked:
        raise ValueError(f"Table SQLite non autorisée : {', '.join(sorted(blocked))}.")
    matches = list(re.finditer(r"(?is)\blimit\s+(-?\d+)(?:\s*,\s*(\d+))?", lexical))
    if matches:
        # SQLite also accepts LIMIT offset,count; cap count while preserving offset.
        match = matches[-1]
        number_span = match.span(2) if match.group(2) is not None else match.span(1)
        if int(match.group(2) or match.group(1)) > cap or int(match.group(2) or match.group(1)) < 0:
            core = core[:number_span[0]] + str(cap) + core[number_span[1]:]
    else:
        core += f" LIMIT {cap}"
    return core


def _database_path(value: str | Path | None = None) -> Path:
    raw = str(value if value is not None else getattr(config, "DATABASE_URL", config.DATABASE_PATH))
    if raw.startswith("sqlite:////"):
        raw = "/" + raw[len("sqlite:////"):]
    elif raw.startswith("sqlite:///"):
        raw = raw[len("sqlite:///"):]
    elif raw.startswith("sqlite://"):
        raise ValueError("Seules les URL SQLite fichier (sqlite:///...) sont prises en charge.")
    path = Path(raw).expanduser()
    # Windows drive paths are retained as a path string (useful on Windows deployments).
    return path if path.is_absolute() or re.match(r"^[A-Za-z]:[\\/]", raw) else ROOT / path


def _connect_readonly(database: str | Path | sqlite3.Connection):
    if isinstance(database, sqlite3.Connection):
        return database, False
    path = _database_path(database)
    return sqlite3.connect(f"file:{quote(str(path))}?mode=ro", uri=True), True


def _schema_summary(database: str | Path | sqlite3.Connection | None = None) -> str:
    conn = None
    close = False
    try:
        conn, close = _connect_readonly(database if database is not None else config.DATABASE_URL)
        names = conn.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name").fetchall()
        lines = []
        for (table,) in names:
            if table not in ALLOWED_TABLES:
                continue
            escaped = table.replace('"', '""')
            cols = conn.execute(f'PRAGMA table_info("{escaped}")').fetchall()
            fks = conn.execute(f'PRAGMA foreign_key_list("{escaped}")').fetchall()
            col_desc = ", ".join(f"{col[1]} {col[2] or 'ANY'}" for col in cols)
            fk_desc = "; ".join(f"{fk[3]} -> {fk[2]}.{fk[4]}" for fk in fks)
            lines.append(f"{table}: {col_desc}" + (f" | foreign keys: {fk_desc}" if fk_desc else ""))
        summary = "\n".join(lines) or "Aucune table dans la base SQLite."
        if "seasons" in {row[0] for row in names}:
            labels = [row[0] for row in conn.execute("SELECT label FROM seasons ORDER BY label").fetchall()]
            summary += "\nSaisons présentes (label): " + (", ".join(str(label) for label in labels) if labels else "aucune")
            summary += f"\nNombre de saisons: {len(labels)}"
        return summary
    except Exception as exc:
        logger.exception("Schema introspection failed")
        return f"Schéma non inspecté ({type(exc).__name__}: {exc})."
    finally:
        if close and conn is not None:
            conn.close()


def _read_only_execute(database: str | Path | sqlite3.Connection, sql: str) -> list[dict[str, Any]]:
    conn, close = _connect_readonly(database)
    conn.row_factory = sqlite3.Row
    previous_query_only = conn.execute("PRAGMA query_only").fetchone()[0]
    try:
        conn.execute("PRAGMA query_only=ON")
        denied = {getattr(sqlite3, n) for n in (
            "SQLITE_INSERT SQLITE_UPDATE SQLITE_DELETE SQLITE_CREATE_INDEX SQLITE_CREATE_TABLE SQLITE_CREATE_TEMP_INDEX SQLITE_CREATE_TEMP_TABLE SQLITE_CREATE_TEMP_TRIGGER SQLITE_CREATE_TEMP_VIEW SQLITE_CREATE_TRIGGER SQLITE_CREATE_VIEW SQLITE_DROP_INDEX SQLITE_DROP_TABLE SQLITE_DROP_TEMP_INDEX SQLITE_DROP_TEMP_TABLE SQLITE_DROP_TEMP_TRIGGER SQLITE_DROP_TEMP_VIEW SQLITE_DROP_TRIGGER SQLITE_DROP_VIEW SQLITE_ALTER_TABLE SQLITE_ATTACH SQLITE_DETACH SQLITE_PRAGMA SQLITE_TRANSACTION"
        ).split() if hasattr(sqlite3, n)}
        def authorizer(action, arg1, arg2, db_name, trigger):
            if action in denied:
                return sqlite3.SQLITE_DENY
            if action == sqlite3.SQLITE_READ and arg1 and arg1.lower() not in ALLOWED_TABLES:
                return sqlite3.SQLITE_DENY
            if action == sqlite3.SQLITE_FUNCTION and (arg2 or arg1 or "").lower() in {"load_extension", "readfile", "writefile"}:
                return sqlite3.SQLITE_DENY
            return sqlite3.SQLITE_OK
        conn.set_authorizer(authorizer)
        cursor = conn.execute(sql)
        return [dict(row) for row in cursor.fetchmany(int(getattr(config, "SQL_MAX_LIMIT", 1000)))]
    finally:
        conn.set_authorizer(None)
        if not close and not previous_query_only:
            conn.execute("PRAGMA query_only=OFF")
        if close:
            conn.close()


class NBASQLAgent:
    """Client SQL Gemini; conserve les méthodes historiques execute_sql et ask."""
    def __init__(self, model: str | None = None, engine=None, client=None):
        self._provided_connection = None
        if isinstance(engine, sqlite3.Connection):
            self.database = engine
            self._provided_connection = engine
        elif engine is not None and not isinstance(engine, (str, Path)):
            if getattr(getattr(engine, "dialect", None), "name", None) == "sqlite":
                dbname = getattr(getattr(engine, "url", None), "database", None)
                if not dbname or dbname == ":memory:":
                    raise ValueError("Le moteur SQLAlchemy doit pointer vers un fichier SQLite.")
                self.database = dbname
            else:
                raise TypeError("NBASQLAgent accepte uniquement SQLite.")
        else:
            self.database = engine if engine is not None else config.DATABASE_URL
        self.model = model or getattr(config, "SQL_GEMINI_MODEL", "gemini-2.0-flash")
        self.client = client
        self.schema_summary = _schema_summary(self.database)
        logger.info("NBA SQL agent initialized (database=%s)", "injected connection" if self._provided_connection else self.database)

    def _gemini(self):
        if self.client is None:
            from src.llm.gemini_client import GeminiClient
            self.client = GeminiClient(model_name=self.model)
        return self.client

    def _generate_sql(self, question: str) -> str:
        examples = "\n".join(f"Question: {q}\nSQL SQLite: {sql}" for q, sql in FEW_SHOT_EXAMPLES)
        prompt = ("Écris une seule requête SQL SQLite SELECT ou WITH ... SELECT. Aucun accès aux tables autres que teams, seasons, players, matches, stats, reports. Aucun commentaire, écriture ou markdown. Pour les dates, utiliser strftime. "
                  "RÈGLE DE SAISON : ne filtre jamais sur seasons.label (alias se.label) sauf si l'utilisateur nomme explicitement une saison. "
                  "Si la base ne contient qu'une seule saison, n'ajoute jamais de clause WHERE se.label = ... ; laisse la requête porter sur cette saison unique. "
                  "Pour agréger toutes les saisons, garde les saisons ensemble ou groupe explicitement par saison au besoin.\nSchéma SQLite réel:\n" + self.schema_summary + "\nExemples:\n" + examples + f"\nQuestion: {question}\nSQL SQLite:")
        logger.debug("Generating SQL for question (%d chars)", len(question))
        response = self._gemini().generate_content(prompt, temperature=0.0)
        result = str(response or "").strip()
        fenced = re.search(r"```(?:sql)?\s*(.*?)```", result, flags=re.I | re.S)
        return (fenced.group(1) if fenced else result).strip()

    def execute_sql(self, sql: str) -> dict[str, Any]:
        safe_sql = sql
        try:
            safe_sql = validate_sql(sql)
            rows = _read_only_execute(self.database, safe_sql)
            logger.info("SQL query executed successfully (%d rows)", len(rows))
            return {"sql": safe_sql, "rows": rows, "error": None}
        except Exception as exc:
            logger.warning("SQL query failed: %s", exc)
            return {"sql": safe_sql, "rows": [], "error": f"{type(exc).__name__}: {exc}"}

    def ask(self, question: str) -> dict[str, Any]:
        sql = ""
        try:
            sql = self._generate_sql(question)
            result = self.execute_sql(sql)
        except Exception as exc:
            logger.exception("SQL question processing failed")
            result = {"sql": sql, "rows": [], "error": f"{type(exc).__name__}: {exc}"}
        result.update(question=question, sql_generated=sql)
        summary = _format_result(result)
        result["answer"] = self._synthesize_answer(question, result.get("rows", []), summary) if not result.get("error") and result.get("rows") else summary
        return result

    def _synthesize_answer(self, question: str, rows: list[dict[str, Any]], fallback: str) -> str:
        """Turn rows into concise prose; model/network/mocked failures keep a deterministic summary."""
        try:
            prompt = ("Réponds en français, de façon naturelle et concise, à la question en te fondant uniquement sur les résultats SQL. "
                      "Ne prétends pas savoir ce que les résultats ne montrent pas. Donne les valeurs utiles et n'inclus pas de SQL.\n"
                      f"Question : {question}\nRésultats : {json.dumps(rows, ensure_ascii=False, default=str)}")
            client = self._gemini()
            try:
                response = client.generate_content(prompt, temperature=0.2)
            except TypeError:
                response = client.generate_content(prompt)
            text = str(response or "").strip()
            text = re.sub(r"^```(?:\w+)?\s*|\s*```$", "", text, flags=re.I).strip()
            if not text or re.match(r"(?is)^(select|with)\b", text):
                return fallback
            return text
        except Exception as exc:
            logger.info("SQL result synthesis unavailable; using formatted result (%s)", type(exc).__name__)
            return fallback

    def as_langchain_tool(self, name: str = "nba_sql_query", description: str = "Interroge les statistiques NBA avec une requête en langage naturel."):
        try:
            from langchain_core.tools import StructuredTool
        except ImportError as exc:
            raise ImportError("La création de l'outil nécessite langchain_core; installez langchain-core.") from exc
        return StructuredTool.from_function(func=lambda question: self.ask(question), name=name,
                                            description=description)

    def create_sql_langchain_tool(self, name: str = "nba_sql_query", description: str = "Interroge les statistiques NBA avec une requête en langage naturel."):
        return self.as_langchain_tool(name=name, description=description)


def create_sql_langchain_tool(agent: NBASQLAgent | None = None, **kwargs):
    return (agent or NBASQLAgent()).as_langchain_tool(**kwargs)


def query_nba_sql(question: str, agent: NBASQLAgent | None = None, **agent_kwargs) -> dict[str, Any]:
    """Direct callable interface for application code and tests."""
    return (agent or NBASQLAgent(**agent_kwargs)).ask(question)


def _format_result(result: dict[str, Any]) -> str:
    if result.get("error"):
        return f"La requête SQL a échoué : {result['error']}"
    rows = result.get("rows", [])
    if not rows:
        return "La requête n'a retourné aucune ligne."
    return f"Résultat SQL ({len(rows)} ligne(s)) : {json.dumps(rows, ensure_ascii=False, default=str)}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Outil SQL NBA SQLite en lecture seule")
    parser.add_argument("-q", "--question", action="append")
    parser.add_argument("--model", default=None)
    parser.add_argument("--db", default=None)
    args = parser.parse_args()
    agent = NBASQLAgent(model=args.model, engine=args.db)
    for question in args.question or ["Combien de joueurs ?"]:
        print(json.dumps(agent.ask(question), ensure_ascii=False, indent=2, default=str))

if __name__ == "__main__":
    main()
