"""Agent SQL NBA SQLite en lecture seule avec génération SQL Gemini et traçabilité."""
from __future__ import annotations

import argparse
import json
import re
import sqlite3
import sys
from pathlib import Path
from typing import Any
from urllib.parse import quote

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src import config
from src.ssl_bypass import apply_ssl_bypass
from langchain_core.tools import StructuredTool


apply_ssl_bypass()
FEW_SHOT_EXAMPLES = [
    ("Combien de joueurs sont enregistrés ?", "SELECT count(*) AS nb_joueurs FROM players"),
    ("Quels sont les 5 meilleurs joueurs en points ?", "SELECT p.name, t.team_code, s.points FROM stats s JOIN players p ON p.player_id=s.player_id JOIN teams t ON t.team_id=s.team_id ORDER BY s.points DESC LIMIT 5"),
    ("Nombre de joueurs par équipe", "SELECT t.team_code, t.team_name, count(*) AS nb_joueurs FROM players p JOIN teams t ON t.team_id=p.team_id GROUP BY t.team_code, t.team_name ORDER BY nb_joueurs DESC LIMIT 30"),
    ("Moyenne des points par saison", "SELECT se.label, round(avg(s.points), 2) AS moyenne_points FROM stats s JOIN seasons se ON se.season_id=s.season_id GROUP BY se.label ORDER BY se.label LIMIT 20"),
    ("Joueurs qui ont joué au moins 70 matchs", "SELECT p.name, s.games_played FROM stats s JOIN players p ON p.player_id=s.player_id WHERE s.games_played >= 70 ORDER BY s.games_played DESC LIMIT 100"),
]
_FORBIDDEN = re.compile(r"\b(?:insert|update|delete|drop|alter|truncate|create|grant|revoke|replace|merge|copy|call|execute|do|vacuum|attach|detach|pragma|into|load_extension)\b", re.I)
_COMMENT_OR_STRING = re.compile(r"--[^\n]*|/\*[\s\S]*?\*/|'(?:''|[^'])*'|\"(?:\"\"|[^\"])*\"")


_SQL_CAST_TYPES = (
    r"smallint|integer|int|bigint|real|float|double(?:\s+precision)?|numeric|decimal|"
    r"text|varchar|character(?:\s+varying)?|char|boolean|bool|date|datetime|timestamp|blob"
)
_CAST_RE = re.compile(
    rf"(?P<column>(?:\"(?:\"\"|[^\"])+\"|`[^`]+`|[A-Za-z_][A-Za-z0-9_$]*)"
    rf"(?:\s*\.\s*(?:\"(?:\"\"|[^\"])+\"|`[^`]+`|[A-Za-z_][A-Za-z0-9_$]*))*)"
    rf"\s*::\s*(?P<type>{_SQL_CAST_TYPES})(?:\s*\(\s*\d+(?:\s*,\s*\d+)?\s*\))?",
    re.IGNORECASE,
)


def _rewrite_sql_code(code: str) -> str:
    """Réécrit des idiomes PostgreSQL simples dans le code SQL, hors littéraux."""
    code = re.sub(r"\bILIKE\b", "LIKE", code, flags=re.IGNORECASE)
    code = _CAST_RE.sub(lambda match: f"CAST({match.group('column')} AS {match.group('type')})", code)
    code = re.sub(r"\bNOW\s*\(\s*\)", "datetime('now')", code, flags=re.IGNORECASE)
    code = re.sub(r"\bTRUE\b", "1", code, flags=re.IGNORECASE)
    code = re.sub(r"\bFALSE\b", "0", code, flags=re.IGNORECASE)
    return code


def normalize_sql(sql: str) -> str:
    """Normalise des incompatibilités SQL courantes sans toucher aux littéraux.

    Les identifiants cités restent protégés des substitutions lexicales; les casts
    de colonnes citées (par exemple ``"col name"::text``) sont néanmoins convertis.
    Les commentaires restent inchangés et sont rejetés par validate_sql.
    """
    if not isinstance(sql, str):
        return sql
    literals: list[str] = []

    def mask_literal(match: re.Match[str]) -> str:
        literals.append(match.group(0))
        return f"\x00LITERAL{len(literals) - 1}\x00"

    # Les apostrophes seulement délimitent ici les littéraux SQL; les autres
    # formes entre guillemets sont identifiants SQLite et doivent rester castables.
    masked = re.sub(r"'(?:''|[^'])*'", mask_literal, sql)
    masked = _CAST_RE.sub(
        lambda match: f"CAST({match.group('column')} AS {match.group('type')})", masked
    )

    # Remplacer les mots-clés uniquement hors identifiants cités.
    parts: list[str] = []
    code_start = 0
    i = 0
    while i < len(masked):
        if masked[i] in '\"`[':
            if code_start < i:
                parts.append(_rewrite_sql_code(masked[code_start:i]))
            opener = masked[i]
            closer = ']' if opener == '[' else opener
            start = i
            i += 1
            while i < len(masked):
                if masked[i] == closer:
                    if i + 1 < len(masked) and masked[i + 1] == closer and opener != '[':
                        i += 2
                        continue
                    i += 1
                    break
                i += 1
            parts.append(masked[start:i])
            code_start = i
        else:
            i += 1
    if code_start < len(masked):
        parts.append(_rewrite_sql_code(masked[code_start:]))
    normalized = "".join(parts)
    normalized = re.sub(
        r"\x00LITERAL(\d+)\x00", lambda match: literals[int(match.group(1))], normalized
    ).rstrip()
    # Plusieurs terminateurs consécutifs en fin de requête sont inoffensifs;
    # les terminateurs internes restent soumis au contrôle mono-instruction.
    return re.sub(r";+$", "", normalized).rstrip()


def validate_sql(sql: str, max_limit: int | None = None) -> str:
    """N'accepte que SELECT/WITH, une instruction, sans commentaire, avec LIMIT plafonné."""
    if not isinstance(sql, str) or not sql.strip():
        raise ValueError("Requête SQL vide.")
    cap = int(max_limit or config.SQL_MAX_LIMIT)
    if cap < 1:
        raise ValueError("SQL_MAX_LIMIT doit être supérieur à zéro.")
    core = sql.strip()
    if any(token in core for token in ("--", "/*", "*/")):
        raise ValueError("Les commentaires SQL ne sont pas autorisés.")
    if core.endswith(";"):
        core = core[:-1].rstrip()
    if ";" in core:
        raise ValueError("Une seule instruction SQL est autorisée.")
    lexical = _COMMENT_OR_STRING.sub(" ", core)
    if _FORBIDDEN.search(lexical):
        raise ValueError("Mot-clé SQL interdit en lecture seule.")
    if not re.match(r"(?is)^\s*(select|with)\b", lexical) or not re.search(r"(?is)\bselect\b", lexical):
        raise ValueError("Seules les requêtes SELECT ou WITH ... SELECT sont permises.")
    if re.search(r"(?is)\bwith\s+recursive\b", lexical):
        raise ValueError("WITH RECURSIVE n'est pas autorisé.")
    if re.search(r"(?is)\b(?:randomblob|readfile|writefile|load_extension)\s*\(", lexical):
        raise ValueError("Fonction SQLite à risque interdite.")
    matches = list(re.finditer(r"(?is)\blimit\s+(\d+)\b", lexical))
    if matches:
        match = matches[-1]
        if int(match.group(1)) > cap:
            core = core[:match.start(1)] + str(cap) + core[match.end(1):]
    else:
        core += f" LIMIT {cap}"
    return core


def _database_path(value: str | Path | None = None) -> Path:
    """Convertit le paramètre configuré en chemin absolu SQLite."""
    raw = str(value or config.DATABASE_URL)
    if raw.startswith("sqlite:///"):
        # Trois barres pour un chemin relatif, quatre pour un chemin absolu.
        raw = raw[len("sqlite:///"):]
    elif raw.startswith("sqlite://"):
        raise ValueError("Seules les URL SQLite fichier (sqlite:///...) sont prises en charge.")
    else:
        raw = str(config.DATABASE_PATH)
    path = Path(raw).expanduser()
    return path if path.is_absolute() else ROOT / path


def _schema_summary(database: str | Path | sqlite3.Connection | None = None) -> str:
    """Inspecte dynamiquement sqlite_master et PRAGMA table_info."""
    conn = None
    close = False
    try:
        if isinstance(database, sqlite3.Connection):
            conn = database
        else:
            path = _database_path(database)
            conn = sqlite3.connect(f"file:{quote(str(path))}?mode=ro", uri=True)
            close = True
        tables = conn.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name").fetchall()
        lines = []
        for (table,) in tables:
            cols = conn.execute(f'PRAGMA table_info("{table.replace(chr(34), chr(34)*2)}")').fetchall()
            lines.append(f"{table}: " + ", ".join(str(col[1]) for col in cols))
        return "\n".join(lines) or "Aucune table dans la base SQLite."
    except Exception as exc:
        return f"Schéma non inspecté ({type(exc).__name__}: {exc})."
    finally:
        if close and conn is not None:
            conn.close()


def _read_only_execute(database: str | Path, sql: str) -> list[dict[str, Any]]:
    """Exécute en mode URI read-only, query_only et avec authorizer SQLite."""
    path = _database_path(database)
    conn = sqlite3.connect(f"file:{quote(str(path))}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA query_only=ON")
        def authorizer(action, arg1, arg2, db_name, trigger):
            denied = {sqlite3.SQLITE_INSERT, sqlite3.SQLITE_UPDATE, sqlite3.SQLITE_DELETE,
                      sqlite3.SQLITE_CREATE_INDEX, sqlite3.SQLITE_CREATE_TABLE,
                      sqlite3.SQLITE_CREATE_TEMP_INDEX, sqlite3.SQLITE_CREATE_TEMP_TABLE,
                      sqlite3.SQLITE_CREATE_TEMP_TRIGGER, sqlite3.SQLITE_CREATE_TEMP_VIEW,
                      sqlite3.SQLITE_CREATE_TRIGGER, sqlite3.SQLITE_CREATE_VIEW,
                      sqlite3.SQLITE_DROP_INDEX, sqlite3.SQLITE_DROP_TABLE,
                      sqlite3.SQLITE_DROP_TEMP_INDEX, sqlite3.SQLITE_DROP_TEMP_TABLE,
                      sqlite3.SQLITE_DROP_TEMP_TRIGGER, sqlite3.SQLITE_DROP_TEMP_VIEW,
                      sqlite3.SQLITE_DROP_TRIGGER, sqlite3.SQLITE_DROP_VIEW,
                      sqlite3.SQLITE_ALTER_TABLE, sqlite3.SQLITE_ATTACH, sqlite3.SQLITE_DETACH,
                      sqlite3.SQLITE_PRAGMA, sqlite3.SQLITE_TRANSACTION}
            return sqlite3.SQLITE_DENY if action in denied else sqlite3.SQLITE_OK
        conn.set_authorizer(authorizer)
        cursor = conn.execute(sql)
        return [dict(row) for row in cursor.fetchmany(int(config.SQL_MAX_LIMIT))]
    finally:
        conn.close()


class NBASQLAgent:
    """Client SQL Gemini (API publique compatible avec les appels précédents)."""
    def __init__(self, model: str | None = None, engine=None, client=None):
        self.database = engine if isinstance(engine, (str, Path)) else config.DATABASE_URL
        if engine is not None and not isinstance(engine, (str, Path)):
            # Compatibilité avec l'ancien paramètre engine pour les moteurs SQLAlchemy SQLite.
            if isinstance(engine, sqlite3.Connection):
                self.database = config.DATABASE_PATH
                self._provided_connection = engine
            elif getattr(getattr(engine, "dialect", None), "name", None) == "sqlite":
                database_name = getattr(getattr(engine, "url", None), "database", None)
                if not database_name or database_name == ":memory:":
                    raise ValueError("Le moteur SQLAlchemy doit pointer vers un fichier SQLite.")
                self.database = database_name
                self._provided_connection = None
            else:
                raise TypeError("NBASQLAgent accepte uniquement SQLite.")
        else:
            self._provided_connection = None
        self.model = model or config.SQL_GEMINI_MODEL
        self.client = client
        self.schema_summary = _schema_summary(self._provided_connection or self.database)

    def _gemini(self):
        if self.client is None:
            from src.llm.gemini_client import GeminiClient
            self.client = GeminiClient(model_name=self.model)
        return self.client

    def _generate_sql(self, question: str) -> str:
        examples = "\n".join(f"Question: {q}\nSQL SQLite: {sql}" for q, sql in FEW_SHOT_EXAMPLES)
        prompt = (
            "Écris une seule requête en dialecte SQLite, SELECT ou WITH ... SELECT uniquement. "
            "Interdits : syntaxe PostgreSQL (ILIKE, ::cast, NOW(), DATE_TRUNC, EXTRACT), "
            "TOP, SERIAL, STRING_AGG et CONCAT. Pour une recherche insensible à la casse, "
            "utilise LOWER(col) LIKE LOWER('%x%') (SQLite LIKE est insensible à la casse ASCII). "
            "Concatène avec ||; convertis avec CAST(expr AS type); traite les dates avec date() "
            "ou strftime(); utilise GROUP_CONCAT; utilise LIMIT, jamais TOP. "
            "Pour division flottante, utilise 1.0*expr ou CAST(... AS REAL); évite la division "
            "par zéro avec NULLIF(denominateur, 0). Pas d'écriture, pas de markdown ni explication. "
            "Aucun booléen SQL TRUE/FALSE : utilise 1/0.\nSchéma SQLite réel:\n" + self.schema_summary +
            "\nExemples:\n" + examples + f"\nQuestion: {question}\nSQL SQLite:"
        )
        response = self._gemini().generate_content(prompt, temperature=0.0)
        result = str(response or "").strip()
        fenced = re.search(r"```(?:sql)?\s*(.*?)```", result, flags=re.I | re.S)
        return (fenced.group(1) if fenced else result).strip()

    def execute_sql(self, sql: str) -> dict[str, Any]:
        safe_sql = sql
        try:
            safe_sql = validate_sql(normalize_sql(sql))
            if self._provided_connection is not None:
                conn = self._provided_connection
                previous_query_only = conn.execute("PRAGMA query_only").fetchone()[0]
                denied = {sqlite3.SQLITE_INSERT, sqlite3.SQLITE_UPDATE, sqlite3.SQLITE_DELETE,
                          sqlite3.SQLITE_CREATE_INDEX, sqlite3.SQLITE_CREATE_TABLE,
                          sqlite3.SQLITE_CREATE_TEMP_INDEX, sqlite3.SQLITE_CREATE_TEMP_TABLE,
                          sqlite3.SQLITE_CREATE_TEMP_TRIGGER, sqlite3.SQLITE_CREATE_TEMP_VIEW,
                          sqlite3.SQLITE_CREATE_TRIGGER, sqlite3.SQLITE_CREATE_VIEW,
                          sqlite3.SQLITE_DROP_INDEX, sqlite3.SQLITE_DROP_TABLE,
                          sqlite3.SQLITE_DROP_TEMP_INDEX, sqlite3.SQLITE_DROP_TEMP_TABLE,
                          sqlite3.SQLITE_DROP_TEMP_TRIGGER, sqlite3.SQLITE_DROP_TEMP_VIEW,
                          sqlite3.SQLITE_DROP_TRIGGER, sqlite3.SQLITE_DROP_VIEW,
                          sqlite3.SQLITE_ALTER_TABLE, sqlite3.SQLITE_ATTACH, sqlite3.SQLITE_DETACH,
                          sqlite3.SQLITE_PRAGMA, sqlite3.SQLITE_TRANSACTION}
                def authorizer(action, arg1, arg2, db_name, trigger):
                    return sqlite3.SQLITE_DENY if action in denied else sqlite3.SQLITE_OK
                try:
                    conn.execute("PRAGMA query_only=ON")
                    conn.set_authorizer(authorizer)
                    cursor = conn.execute(safe_sql)
                    columns = [description[0] for description in (cursor.description or [])]
                    rows = [dict(row) if isinstance(row, sqlite3.Row) else dict(zip(columns, row))
                            for row in cursor.fetchmany(int(config.SQL_MAX_LIMIT))]
                finally:
                    conn.set_authorizer(None)
                    if not previous_query_only:
                        conn.execute("PRAGMA query_only=OFF")
            else:
                rows = _read_only_execute(self.database, safe_sql)
            return {"sql": safe_sql, "rows": rows, "error": None}
        except Exception as exc:
            return {"sql": safe_sql, "rows": [], "error": f"{type(exc).__name__}: {exc}"}

    def ask(self, question: str) -> dict[str, Any]:
        sql = ""
        try:
            sql = self._generate_sql(question)
            result = self.execute_sql(sql)
        except Exception as exc:
            result = {"sql": sql, "rows": [], "error": f"{type(exc).__name__}: {exc}"}
        result["question"] = question
        result["sql_generated"] = sql
        result["answer"] = _format_result(result)
        return result

def _format_result(result: dict[str, Any]) -> str:
    if result.get("error"):
        return f"La requête SQL a échoué : {result['error']}"
    rows = result.get("rows", [])
    if not rows:
        return "La requête n'a retourné aucune ligne."
    return f"Résultat SQL ({len(rows)} ligne(s)) : {json.dumps(rows, ensure_ascii=False, default=str)}"

def build_nba_sql_tool(db_path: str = "data/processed/nba.db") -> StructuredTool:
    """Expose l'agent SQL sous forme de Tool LangChain."""
    agent = NBASQLAgent(db_path)  # adapte les arguments au vrai constructeur

    def _run(question: str) -> str:
        result = agent.answer(question)  # adapte au vrai nom de la méthode
        return result if isinstance(result, str) else str(result)

    return StructuredTool.from_function(
        func=_run,
        name="nba_sql",
        description=(
            "Répond aux questions chiffrées NBA (statistiques, classements, "
            "comparaisons) en générant et exécutant du SQL en lecture seule."
        ),
    )


nba_sql_tool = build_nba_sql_tool()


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
