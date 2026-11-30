"""
load_excel_to_db.py — Pipeline d'ingestion Excel -> PostgreSQL (schéma nba)

1. Lecture des feuilles Excel (pandas/openpyxl)
2. Normalisation des noms de colonnes
3. Validation ligne par ligne via Pydantic (modèle généré depuis la structure de la table)
4. Insertion idempotente (ON CONFLICT DO NOTHING) via SQLAlchemy + psycopg2

Usage :
    python src/ingestion/load_excel_to_db.py --list-sheets   # voir les noms des feuilles
    python src/ingestion/load_excel_to_db.py                # ingérer
"""

import os
import sys
import unicodedata
from decimal import Decimal

import pandas as pd
from dotenv import load_dotenv
from pydantic import create_model, ValidationError
from sqlalchemy import create_engine, inspect, MetaData, Table
from sqlalchemy.dialects.postgresql import insert as pg_insert

load_dotenv()

DATABASE_URL = os.getenv("DATABASE_URL")
EXCEL_PATH = os.getenv("EXCEL_PATH")
SCHEMA = "nba"

# ⚠️ Adapte les noms de feuilles à ton fichier (vérifie avec --list-sheets)
SHEET_TO_TABLE = {
    "Equipe": "teams",
    "Joueurs": "players",
    "Matchs": "matches",
    "Stats": "stats",
    "Rapports": "reports",
}


def normalize_col(name: str) -> str:
    """'Nom Joueur (pts)' -> 'nom_joueur_pts'"""
    name = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode()
    for ch in "()-./":
        name = name.replace(ch, "_")
    return name.strip().lower().replace(" ", "_").strip("_")


def build_pydantic_model(engine, table_name: str):
    """Génère un modèle Pydantic à partir des colonnes réelles de la table PostgreSQL."""
    insp = inspect(engine)
    fields = {}
    for col in insp.get_columns(table_name, schema=SCHEMA):
        try:
            py_type = col["type"].python_type
        except NotImplementedError:
            py_type = str
        # champ optionnel si nullable OU si la colonne a une valeur par défaut en base
        if col.get("nullable", True) or col.get("default") is not None:
            fields[col["name"]] = (py_type, None)
        else:
            fields[col["name"]] = (py_type, ...)
    return create_model(f"{table_name}_row", **fields)


def clean_value(v):
    """Convertit les valeurs pandas (NaN, Timestamp, Decimal...) en valeurs Python propres."""
    if v is None or v is pd.NaT or (isinstance(v, float) and pd.isna(v)):
        return None
    if isinstance(v, pd.Timestamp):
        return v.to_pydatetime()          # Pydantic tronquera en date si besoin
    if isinstance(v, Decimal):
        return float(v)
    if isinstance(v, float) and v.is_integer():
        return int(v)                      # ex: id lu en 1.0 -> 1
    return v


def ingest_sheet(engine, sheet: str, table_name: str) -> int:
    df = pd.read_excel(EXCEL_PATH, sheet_name=sheet)
    df.columns = [normalize_col(c) for c in df.columns]
    df = df.dropna(how="all").where(pd.notna(df), None)

    Model = build_pydantic_model(engine, table_name)
    metadata = MetaData(schema=SCHEMA)
    table = Table(table_name, metadata, autoload_with=engine)
    valid_cols = set(table.c.keys())

    inserted, errors = 0, []
    with engine.begin() as conn:
        for i, row in df.iterrows():
            data = {k: clean_value(v) for k, v in row.to_dict().items() if k in valid_cols}
            try:
                obj = Model(**data)                       # ✅ validation Pydantic
            except ValidationError as e:
                err = e.errors()[0]
                errors.append(f"ligne {i + 2} : champ '{err['loc'][0]}' -> {err['msg']} | {data}")
                continue
            stmt = pg_insert(table).values(**obj.model_dump()).on_conflict_do_nothing()
            conn.execute(stmt)                            # ✅ insertion
            inserted += 1

    if errors:
        print(f"⚠️  {len(errors)} ligne(s) rejetée(s) sur '{sheet}' :")
        for e in errors[:10]:
            print("   -", e)
    print(f"✅ {sheet:<12} -> nba.{table_name:<10} : {inserted} ligne(s) insérée(s)")
    return inserted


def main():
    if not DATABASE_URL or not EXCEL_PATH:
        sys.exit("❌ DATABASE_URL et EXCEL_PATH doivent être définis dans le .env")
    if "--list-sheets" in sys.argv:
        print("Feuilles trouvées dans le Excel :", pd.ExcelFile(EXCEL_PATH).sheet_names)
        return

    engine = create_engine(DATABASE_URL)
    sheets = pd.ExcelFile(EXCEL_PATH).sheet_names
    total = 0
    for sheet, table in SHEET_TO_TABLE.items():
        if sheet not in sheets:
            print(f"⏭️  Feuille '{sheet}' absente du fichier — ignorée.")
            continue
        total += ingest_sheet(engine, sheet, table)
    print(f"\n🎉 Total inséré : {total} lignes")


if __name__ == "__main__":
    main()