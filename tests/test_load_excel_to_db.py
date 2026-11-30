"""Tests de la source optionnelle load_excel_to_db.py."""
import pytest

pytestmark = pytest.mark.skip(
    reason="Module source load_excel_to_db.py absent des fichiers fournis; test non exécutable."
)


def test_database_loader_source_is_not_part_of_uploaded_project():
    from database.load_excel_to_db import load_excel_to_db  # pragma: no cover
    assert callable(load_excel_to_db)
