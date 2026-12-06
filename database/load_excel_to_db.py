"""Importe les statistiques Excel NBA dans SQLite, de façon idempotente."""
from __future__ import annotations
import argparse
import csv
import logging
import math
import os
import sqlite3
import sys
from datetime import time
from pathlib import Path
from typing import Any
import pandas as pd
from pydantic import BaseModel, ConfigDict, StrictInt, ValidationError, create_model
from src.observability import set_span_attributes, span

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
try:
    from src import config
    from src.ssl_bypass import apply_ssl_bypass
    apply_ssl_bypass()
    DEFAULT_EXCEL = Path(config.EXCEL_PATH)
    DEFAULT_DB = Path(config.DATABASE_PATH)
    REJECTS_PATH = Path(config.REJECTS_CSV_PATH)
except (ImportError, AttributeError):  # Standalone use outside the src project.
    config = None
    DEFAULT_EXCEL = ROOT / "data/raw/regular NBA.xlsx"
    DEFAULT_DB = ROOT / "data/processed/nba.db"
    REJECTS_PATH = ROOT / "data/processed/nba_rejects.csv"

logger = logging.getLogger(__name__)
DDL_PATH = Path(__file__).with_name("nba_db_createdb.sql")
ALIASES: dict[str, str] = {
    "Player": "name", "Team": "team_code", "Age": "age", "GP": "games_played",
    "W": "wins", "L": "losses", "Min": "minutes", "PTS": "points",
    "FGM": "fgm", "FGA": "fga", "FG%": "fg_pct", "15:00:00": "three_pm",
    "3PM": "three_pm", "3PA": "three_pa", "3P%": "three_pct", "FTM": "ftm",
    "FTA": "fta", "FT%": "ft_pct", "OREB": "offensive_rebounds",
    "DREB": "defensive_rebounds", "REB": "rebounds", "AST": "assists",
    "TOV": "turnovers", "STL": "steals", "BLK": "blocks", "PF": "personal_fouls",
    "FP": "fantasy_points", "DD2": "double_doubles", "TD3": "triple_doubles",
    "+/-": "plus_minus", "OFFRTG": "offensive_rating", "DEFRTG": "defensive_rating",
    "NETRTG": "net_rating", "AST%": "assist_pct", "AST/TO": "assist_to_turnover",
    "AST RATIO": "assist_ratio", "OREB%": "offensive_rebound_pct",
    "DREB%": "defensive_rebound_pct", "REB%": "rebound_pct", "TO RATIO": "turnover_ratio",
    "EFG%": "effective_fg_pct", "TS%": "true_shooting_pct", "USG%": "usage_pct",
    "PACE": "pace", "PIE": "pie", "POSS": "possessions",
}
STAT_FIELDS = list(dict.fromkeys(v for v in ALIASES.values() if v not in {"name", "team_code"}))
INTEGER_FIELDS = {"age", "games_played", "wins", "losses"}


def _db_path(value: str | Path | None = None) -> Path:
    raw = str(value if value is not None else DEFAULT_DB)
    if raw.startswith("sqlite:///"):
        raw = raw[len("sqlite:///"):]
    elif raw.startswith("sqlite://"):
        raise ValueError("Seules les URL SQLite fichier (sqlite:///...) sont prises en charge.")
    path = Path(raw).expanduser()
    return path if path.is_absolute() else ROOT / path


def _connect(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path)
    db.execute("PRAGMA foreign_keys = ON")
    db.row_factory = sqlite3.Row
    return db


def _clean(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, time):
        return value.strftime("%H:%M:%S")
    if hasattr(value, "item"):
        try:
            value = value.item()
        except (ValueError, AttributeError):
            pass
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _header(value: Any) -> str:
    return value.strftime("%H:%M:%S") if isinstance(value, time) else str(value).strip()


def _model():
    fields: dict[str, tuple[Any, Any]] = {"name": (str, ...), "team_code": (str, ...)}
    for field in STAT_FIELDS:
        fields[field] = ((StrictInt | None), None) if field in INTEGER_FIELDS else (float | None, None)
    return create_model("LigneStatistiqueNBA", __base__=BaseModel,
                        __config__=ConfigDict(extra="forbid"), **fields)


def _ensure_ddl(db: sqlite3.Connection, reset: bool = False) -> None:
    db.execute("PRAGMA foreign_keys = ON")
    if reset:
        db.executescript("DROP TABLE IF EXISTS reports; DROP TABLE IF EXISTS stats; DROP TABLE IF EXISTS matches; DROP TABLE IF EXISTS players; DROP TABLE IF EXISTS seasons; DROP TABLE IF EXISTS teams;")
    db.executescript(DDL_PATH.read_text(encoding="utf-8"))


def _column_map(columns: list[Any]) -> dict[Any, str]:
    """Map actual DataFrame column keys to targets using normalized header aliases.

    Keeping the original key is important: pandas may preserve Excel time headers
    as ``datetime.time`` objects, even though aliases are represented as strings.
    """
    mapped: dict[Any, str] = {}
    used_targets: dict[str, str] = {}
    for col in columns:
        source = _header(col)
        target = ALIASES.get(source)
        if target is None:
            continue
        if target in used_targets:
            logger.warning("Alias collision for target %s: keeping %r, ignoring %r",
                           target, used_targets[target], source)
            continue
        mapped[col] = target
        used_targets[target] = source
    return mapped


def load_workbook(excel_path: Path, db_path: Path, season_label: str, reset: bool = False) -> dict[str, int]:
    excel_path, db_path = Path(excel_path), Path(db_path)
    if not excel_path.is_file():
        raise FileNotFoundError(f"Classeur introuvable : {excel_path}")
    if not DDL_PATH.is_file():
        raise FileNotFoundError(f"DDL introuvable : {DDL_PATH}")
    rejects: list[dict[str, Any]] = []
    counts = {"teams": 0, "seasons": 0, "players": 0, "stats": 0, "rejected": 0}
    with _connect(db_path) as db:
        _ensure_ddl(db, reset)
        with span("database.load_read") as read_span:
            workbook = pd.ExcelFile(excel_path)
            team_df = pd.read_excel(workbook, sheet_name="Equipe") if "Equipe" in workbook.sheet_names else None
            frame = pd.read_excel(workbook, sheet_name="Données NBA", header=1)
            set_span_attributes(read_span, data_rows=len(frame), team_rows=len(team_df) if team_df is not None else 0)
        if team_df is not None:
            for _, row in team_df.iterrows():
                code, name = _clean(row.get("Code")), _clean(row.get("Nom complet de l'équipe"))
                if code is not None and name is not None:
                    code = str(code).strip().upper()
                    name = str(name).strip()
                    if code and name:
                        cur = db.execute("INSERT OR IGNORE INTO teams(team_code, team_name) VALUES (?, ?)", (code, name))
                        counts["teams"] += max(cur.rowcount, 0)
        column_map = _column_map(list(frame.columns))
        mapped_headers = {_header(column) for column in column_map}
        if not {"Player", "Team"}.issubset(mapped_headers):
            missing = {"Player", "Team"} - mapped_headers
            raise ValueError(f"En-têtes obligatoires absents : {sorted(missing)}")
        season_cur = db.execute("INSERT OR IGNORE INTO seasons(label, season_type) VALUES (?, 'regular')", (season_label,))
        counts["seasons"] += max(season_cur.rowcount, 0)
        season_id = db.execute("SELECT season_id FROM seasons WHERE label=?", (season_label,)).fetchone()[0]
        Model = _model()
        for idx, row in frame.iterrows():
            row_number = int(idx) + 3
            raw = {target: _clean(row[source]) for source, target in column_map.items()}
            raw = {key: value for key, value in raw.items() if value is not None}
            # Excel stores integer columns as floats when blanks occur; accept only exact integers.
            for key in INTEGER_FIELDS:
                if isinstance(raw.get(key), float) and raw[key].is_integer():
                    raw[key] = int(raw[key])
            try:
                with span("database.load_validate", row_number=row_number, row_count=1):
                    validated = Model.model_validate(raw)
                    data = validated.model_dump(exclude_none=True)
                    data["name"] = data["name"].strip()
                    data["team_code"] = data["team_code"].strip().upper()
                    if not data["name"] or not data["team_code"]:
                        raise ValueError("Nom de joueur ou code équipe vide.")
                    team = db.execute("SELECT team_id FROM teams WHERE team_code=?", (data["team_code"],)).fetchone()
                    if team is None:
                        raise ValueError(f"Équipe inconnue : {data['team_code']}")
                with span("database.load_insert", row_number=row_number, row_count=1):
                    player_cur = db.execute("INSERT OR IGNORE INTO players(name, team_id) VALUES (?, ?)", (data["name"], team[0]))
                    counts["players"] += max(player_cur.rowcount, 0)
                    player_id = db.execute("SELECT player_id FROM players WHERE name=?", (data["name"],)).fetchone()[0]
                    stat_data = {key: data[key] for key in STAT_FIELDS if key in data}
                    columns = ["player_id", "team_id", "season_id", *stat_data]
                    values = [player_id, team[0], season_id, *stat_data.values()]
                    marks = ",".join("?" for _ in columns)
                    cur = db.execute(f"INSERT OR IGNORE INTO stats ({','.join(columns)}) VALUES ({marks})", values)
                    counts["stats"] += max(cur.rowcount, 0)
            except (ValidationError, ValueError, TypeError, sqlite3.Error) as exc:
                rejects.append({"feuille": "Données NBA", "ligne": row_number,
                                "motif": f"{type(exc).__name__}: {exc}"})
        counts["rejected"] = len(rejects)
        db.commit()
    # A fresh reject file is published only after the database transaction commits.
    reject_path = Path(REJECTS_PATH)
    reject_path.parent.mkdir(parents=True, exist_ok=True)
    with reject_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["feuille", "ligne", "motif"])
        writer.writeheader()
        writer.writerows(rejects)
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description="Importe les statistiques saisonnières NBA dans SQLite")
    parser.add_argument("--excel", type=Path, default=DEFAULT_EXCEL, help="Classeur Excel")
    parser.add_argument("--db", default=str(DEFAULT_DB), help="Fichier SQLite")
    parser.add_argument("--season", default=os.getenv("NBA_SEASON", "saison inconnue"), help="Libellé de saison")
    parser.add_argument("--reset", action="store_true", help="Supprime les tables NBA avant de les recréer")
    args = parser.parse_args()
    result = load_workbook(args.excel.expanduser().resolve(), _db_path(args.db), args.season, args.reset)
    with sqlite3.connect(_db_path(args.db)) as db:
        totals = {table: db.execute(f"SELECT count(*) FROM {table}").fetchone()[0]
                  for table in ("teams", "seasons", "players", "matches", "stats", "reports")}
    print("Import terminé : " + ", ".join(f"{key}={value}" for key, value in result.items()))
    print("Totaux SQLite : " + ", ".join(f"{key}={value}" for key, value in totals.items()))
    print(f"Rejets journalisés : {REJECTS_PATH}")

if __name__ == "__main__":
    main()
