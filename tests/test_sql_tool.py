"""Tests hors ligne alignés sur l'API SQLite publique actuelle."""
from __future__ import annotations

import importlib.util
import sqlite3
import sys
from pathlib import Path

import pytest


def _find_database_module(filename: str) -> Path:
    for parent in Path(__file__).resolve().parents:
        for candidate in (parent / "database" / filename, parent / "src" / "database" / filename):
            if candidate.is_file():
                return candidate
    raise FileNotFoundError(f"database/{filename} introuvable depuis {__file__}")


def _load_module(module_name: str, module_path: Path):
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    if spec is None or spec.loader is None:
        raise ImportError(module_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


SQL_TOOL_PATH = _find_database_module("sql_tool.py")
sqltool = _load_module("sql_tool_under_test", SQL_TOOL_PATH)


def make_db(path):
    with sqlite3.connect(path) as conn:
        conn.executescript(
            """CREATE TABLE teams(team_id INTEGER PRIMARY KEY, team_code TEXT);
            CREATE TABLE seasons(season_id INTEGER PRIMARY KEY, label TEXT);
            CREATE TABLE players(player_id INTEGER PRIMARY KEY, name TEXT, team_id INTEGER REFERENCES teams(team_id));
            CREATE TABLE stats(stat_id INTEGER PRIMARY KEY, player_id INTEGER REFERENCES players(player_id), season_id INTEGER REFERENCES seasons(season_id), points REAL);
            INSERT INTO teams VALUES(1,'LAL'); INSERT INTO seasons VALUES(1,'2024-25');
            INSERT INTO players VALUES(1,'Player One',1); INSERT INTO stats VALUES(1,1,1,42.5);"""
        )


def test_path_resolution_plain_and_url(tmp_path):
    from src import config
    # Un préfixe non-URL est ignoré au profit du réglage configuré par le projet.
    assert sqltool._database_path(r"C:\data\nba.db") == Path(config.DATABASE_PATH)
    assert sqltool._database_path() == Path(config.DATABASE_PATH)
    db = tmp_path / "nba-test.db"
    assert sqltool._database_path(f"sqlite:///{db}") == db
    assert str(config.DATABASE_PATH).replace("\\", "/").endswith("data/processed/nba.db")
    with pytest.raises(ValueError, match="URL SQLite"):
        sqltool._database_path("sqlite://host/database")


def test_injected_connection_runs_on_connection():
    conn = sqlite3.connect(":memory:")
    conn.execute("CREATE TABLE teams(team_id INTEGER, team_code TEXT)")
    conn.execute("INSERT INTO teams VALUES(1,'BOS')")
    agent = sqltool.NBASQLAgent(engine=conn)
    result = agent.execute_sql("SELECT team_code FROM teams")
    assert result["error"] is None and result["rows"] == [{"team_code": "BOS"}]


def test_schema_summary_lists_tables_and_column_names(tmp_path):
    path = tmp_path / "schema.db"
    make_db(path)
    summary = sqltool._schema_summary(f"sqlite:///{path}")
    assert "players: player_id, name, team_id" in summary
    assert "stats: stat_id, player_id, season_id, points" in summary
    assert "points REAL" not in summary
    assert "team_id -> teams.team_id" not in summary


@pytest.mark.parametrize("sql", [
    "DELETE FROM players", "UPDATE players SET name='x'", "DROP TABLE players",
    "SELECT 1; SELECT 2", "SELECT * FROM players -- no", "SELECT load_extension('x')",
    "WITH RECURSIVE x AS (SELECT 1) SELECT * FROM x", "PRAGMA table_info(players)",
])
def test_read_only_guardrails_reject_unsafe_sql(sql):
    with pytest.raises(ValueError):
        sqltool.validate_sql(sql)


@pytest.mark.parametrize("sql", ["SELECT * FROM sqlite_master", "SELECT * FROM sqlite_sequence"])
def test_sqlite_internal_tables_are_not_rejected_by_sql_validator(sql):
    # Le validateur lexical laisse passer ces SELECT; leur exécution dépend de la base.
    assert sqltool.validate_sql(sql).startswith("SELECT")


def test_limit_injection_capping_and_existing_limit():
    assert sqltool.validate_sql("SELECT * FROM players", 25).endswith("LIMIT 25")
    assert "LIMIT 25" in sqltool.validate_sql("SELECT * FROM players LIMIT 999", 25)
    assert sqltool.validate_sql("SELECT * FROM players LIMIT 3", 25).count("LIMIT") == 1


def test_few_shot_prompt_does_not_hardcode_season_filter():
    prompt = "\n".join(example[1] for example in sqltool.FEW_SHOT_EXAMPLES)
    assert "JOIN seasons" in prompt
    assert "WHERE se.label" not in prompt


class FakeLLM:
    def generate_content(self, prompt, temperature=0.0):
        assert "Schéma SQLite réel" in prompt
        assert temperature == 0.0
        return "```sql\nSELECT p.name, s.points FROM stats s JOIN players p ON p.player_id=s.player_id\n```"


def test_end_to_end_query_execution_with_mock_llm(tmp_path):
    path = tmp_path / "nba.db"
    make_db(path)
    agent = sqltool.NBASQLAgent(engine=f"sqlite:///{path}", client=FakeLLM())
    result = agent.ask("joueur avec le plus de points")
    assert result["error"] is None
    assert result["rows"] == [{"name": "Player One", "points": 42.5}]
    assert result["question"] == "joueur avec le plus de points"
    assert result["sql_generated"].startswith("SELECT p.name")


def test_format_result_success_empty_and_error():
    assert "1 ligne(s)" in sqltool._format_result({"rows": [{"x": 1}], "error": None})
    assert "aucune ligne" in sqltool._format_result({"rows": [], "error": None})
    assert "a échoué" in sqltool._format_result({"rows": [], "error": "boom"})


def test_invalid_sql_is_returned_as_error_without_mutating_database(tmp_path):
    path = tmp_path / "nba.db"
    make_db(path)
    result = sqltool.NBASQLAgent(engine=f"sqlite:///{path}").execute_sql("DELETE FROM players")
    assert result["error"].startswith("ValueError:")
    with sqlite3.connect(path) as conn:
        assert conn.execute("SELECT COUNT(*) FROM players").fetchone()[0] == 1
