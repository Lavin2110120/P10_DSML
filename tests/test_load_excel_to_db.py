import csv
import importlib.util
import sqlite3
from datetime import time
from pathlib import Path
import pytest
from openpyxl import Workbook, load_workbook as openpyxl_load_workbook
import pandas as pd

ROOT = next(
    (parent for parent in Path(__file__).resolve().parents
     if (parent / "database" / "load_excel_to_db.py").is_file()),
    None,
)
if ROOT is None:
    raise FileNotFoundError("Impossible de trouver database/load_excel_to_db.py depuis le fichier de test.")
spec = importlib.util.spec_from_file_location("load_excel_to_db", ROOT / "database" / "load_excel_to_db.py")
loader = importlib.util.module_from_spec(spec)
spec.loader.exec_module(loader)


def make_book(path, rows=None, team_code="LAL"):
    wb = Workbook()
    ws = wb.active
    ws.title = "Equipe"
    ws.append(["Code", "Nom complet de l'équipe"])
    ws.append([team_code, "Los Angeles Lakers"])
    data = wb.create_sheet("Données NBA")
    data.append(["NBA data export"])
    data.append(["Player", "Team", "Age", "GP", "W", "L", "PTS"])
    for row in rows or [["LeBron James", "lal", 39, 70, 45, 25, 1800]]:
        data.append(row)
    wb.save(path)
    return path


def test_ddl_executes_and_has_constraints(tmp_path):
    conn = sqlite3.connect(":memory:")
    loader._ensure_ddl(conn)
    assert conn.execute("PRAGMA foreign_keys").fetchone()[0] == 1
    assert conn.execute("SELECT name FROM sqlite_master WHERE name='stats'").fetchone()
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute("INSERT INTO teams(team_code,team_name) VALUES('LAL','Lakers')")
        conn.execute("INSERT INTO seasons(label) VALUES('2025')")
        conn.execute("INSERT INTO players(name,team_id) VALUES('P',1)")
        conn.execute("INSERT INTO stats(player_id,team_id,season_id,points) VALUES(1,1,1,-1)")


def test_ingest_normalizes_codes_and_is_idempotent(tmp_path, monkeypatch):
    xlsx = make_book(tmp_path / "nba.xlsx", team_code=" lal ")
    monkeypatch.setattr(loader, "REJECTS_PATH", tmp_path / "rejects.csv")
    first = loader.load_workbook(xlsx, tmp_path / "nba.db", "2024-25")
    second = loader.load_workbook(xlsx, tmp_path / "nba.db", "2024-25")
    assert first["teams"] == first["players"] == first["stats"] == 1
    assert second["teams"] == second["players"] == second["stats"] == 0
    with sqlite3.connect(tmp_path / "nba.db") as db:
        assert db.execute("select team_code from teams").fetchone()[0] == "LAL"
        assert db.execute("select count(*) from stats").fetchone()[0] == 1


def test_rejects_fractional_integer_and_missing_required_values(tmp_path, monkeypatch):
    rows = [["Fractional Age", "LAL", 25.5, 20, 10, 10, 100],
            ["Fractional GP", "LAL", 25, 20.5, 10, 10, 100],
            [None, "LAL", 25, 20, 10, 10, 100],
            ["No team", None, 25, 20, 10, 10, 100]]
    xlsx = make_book(tmp_path / "invalid.xlsx", rows=rows)
    rejects = tmp_path / "rejects.csv"
    monkeypatch.setattr(loader, "REJECTS_PATH", rejects)
    result = loader.load_workbook(xlsx, tmp_path / "invalid.db", "2024-25")
    assert result["rejected"] == 4
    with rejects.open(encoding="utf-8-sig", newline="") as handle:
        records = list(csv.DictReader(handle))
    assert len(records) == 4
    assert any("age" in r["motif"] for r in records)
    assert any("games_played" in r["motif"] for r in records)


def test_reject_csv_overwritten_each_run(tmp_path, monkeypatch):
    xlsx = make_book(tmp_path / "bad.xlsx", rows=[["Unknown", "XYZ", 30, 10, 5, 5, 50]])
    rejects = tmp_path / "rejects.csv"
    monkeypatch.setattr(loader, "REJECTS_PATH", rejects)
    loader.load_workbook(xlsx, tmp_path / "nba.db", "2024-25")
    first = rejects.read_text(encoding="utf-8-sig")
    loader.load_workbook(xlsx, tmp_path / "nba.db", "2024-25")
    second = rejects.read_text(encoding="utf-8-sig")
    assert first == second
    assert second.count("Données NBA") == 1


def test_column_alias_collision_warns_and_does_not_overwrite(caplog):
    mapping = loader._column_map(["3PM", "15:00:00"])
    assert len(mapping) == 1
    assert "Alias collision" in caplog.text


def test_ingest_datetime_time_column_header(tmp_path, monkeypatch):
    xlsx = make_book(tmp_path / "time_header.xlsx")
    workbook = openpyxl_load_workbook(xlsx)
    data = workbook["Données NBA"]
    data["G2"] = time(15, 0)
    workbook.save(xlsx)

    # Confirm the workbook produces the non-string label that triggered the bug.
    frame = pd.read_excel(xlsx, sheet_name="Données NBA", header=1)
    assert any(isinstance(column, time) and column == time(15, 0) for column in frame.columns)

    monkeypatch.setattr(loader, "REJECTS_PATH", tmp_path / "rejects.csv")
    result = loader.load_workbook(xlsx, tmp_path / "time_header.db", "2024-25")
    assert result["stats"] == 1
    assert result["rejected"] == 0
    with sqlite3.connect(tmp_path / "time_header.db") as db:
        assert db.execute("select three_pm from stats").fetchone()[0] == 1800
