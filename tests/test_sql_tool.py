"""Tests hors ligne de l'agent SQLite, où que le dépôt soit situé."""
from __future__ import annotations

import importlib.util
import sqlite3
import sys
from pathlib import Path

import pytest


def _find_database_module(filename: str) -> Path:
    """Cherche le module dans database/ en remontant depuis ce fichier de test."""
    test_file = Path(__file__).resolve()
    for parent in test_file.parents:
        candidate = parent / "database" / filename
        if candidate.is_file():
            return candidate
    searched = [str(parent / "database" / filename) for parent in test_file.parents]
    raise FileNotFoundError(
        f"Impossible de trouver database/{filename} en remontant depuis {test_file}. "
        f"Chemins vérifiés : {searched}"
    )


def _load_module(module_name: str, module_path: Path):
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Impossible de créer un chargeur Python pour {module_path}")
    module = importlib.util.module_from_spec(spec)
    # L'enregistrement préalable évite les problèmes des chargeurs/imports introspectifs.
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


SQL_TOOL_PATH = _find_database_module("sql_tool.py")
sqltool = _load_module("sql_tool_under_test", SQL_TOOL_PATH)


def make_db(path):
    conn = sqlite3.connect(path)
    conn.executescript(
        """CREATE TABLE teams(team_id INTEGER PRIMARY KEY, team_code TEXT);
        CREATE TABLE seasons(season_id INTEGER PRIMARY KEY, label TEXT);
        CREATE TABLE players(player_id INTEGER PRIMARY KEY, name TEXT, team_id INTEGER REFERENCES teams(team_id));
        CREATE TABLE stats(stat_id INTEGER PRIMARY KEY, player_id INTEGER REFERENCES players(player_id), season_id INTEGER REFERENCES seasons(season_id), points REAL);
        INSERT INTO teams VALUES(1,'LAL'); INSERT INTO seasons VALUES(1,'2024-25');
        INSERT INTO players VALUES(1,'Player One',1); INSERT INTO stats VALUES(1,1,1,42.5);"""
    )
    conn.commit()
    conn.close()


def test_path_resolution_plain_and_url(tmp_path):
    assert sqltool._database_path(tmp_path / "nba.db") == tmp_path / "nba.db"
    assert sqltool._database_path(f"sqlite:///{tmp_path / 'nba.db'}") == tmp_path / "nba.db"
    assert str(sqltool._database_path(r"C:\data\nba.db")).endswith(r"C:\data\nba.db")


def test_injected_connection_runs_on_connection():
    conn = sqlite3.connect(":memory:")
    conn.execute("CREATE TABLE teams(team_id INTEGER, team_code TEXT)")
    conn.execute("INSERT INTO teams VALUES(1,'BOS')")
    agent = sqltool.NBASQLAgent(engine=conn)
    result = agent.execute_sql("SELECT team_code FROM teams")
    assert result["error"] is None and result["rows"] == [{"team_code": "BOS"}]


def test_schema_summary_has_types_and_foreign_keys(tmp_path):
    path = tmp_path / "schema.db"
    make_db(path)
    summary = sqltool._schema_summary(path)
    assert "points REAL" in summary
    assert "team_id INTEGER" in summary
    assert "team_id -> teams.team_id" in summary
    assert "player_id -> players.player_id" in summary


@pytest.mark.parametrize(
    "sql",
    [
        "DELETE FROM players", "UPDATE players SET name='x'", "DROP TABLE players",
        "SELECT 1; SELECT 2", "SELECT * FROM players -- no", "SELECT * FROM sqlite_master",
        "SELECT * FROM sqlite_sequence", "SELECT load_extension('x')",
    ],
)
def test_read_only_guardrails(sql):
    with pytest.raises(ValueError):
        sqltool.validate_sql(sql)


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
        return "```sql\nSELECT p.name, s.points FROM stats s JOIN players p ON p.player_id=s.player_id\n```"


def test_end_to_end_query_execution_with_mock_llm(tmp_path):
    path = tmp_path / "nba.db"
    make_db(path)
    agent = sqltool.NBASQLAgent(engine=path, client=FakeLLM())
    result = agent.ask("joueur avec le plus de points")
    assert result["error"] is None
    assert result["rows"] == [{"name": "Player One", "points": 42.5}]
    assert result["question"] == "joueur avec le plus de points"


def test_langchain_tool_wrapper(monkeypatch):
    class StubStructuredTool:
        @classmethod
        def from_function(cls, func, name, description):
            return {"func": func, "name": name, "description": description}

    import types

    core = types.ModuleType("langchain_core")
    core.__path__ = []
    tools = types.ModuleType("langchain_core.tools")
    tools.StructuredTool = StubStructuredTool
    monkeypatch.setitem(sys.modules, "langchain_core", core)
    monkeypatch.setitem(sys.modules, "langchain_core.tools", tools)
    agent = sqltool.NBASQLAgent(engine=sqlite3.connect(":memory:"), client=FakeLLM())
    wrapped = agent.as_langchain_tool()
    assert wrapped["name"] == "nba_sql_query"
    assert callable(wrapped["func"])
