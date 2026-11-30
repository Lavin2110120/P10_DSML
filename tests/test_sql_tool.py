"""Les modules database/sql_tool.py n'appartiennent pas au lot source fourni."""
def test_sql_tool_source_is_not_part_of_uploaded_project():
    from pathlib import Path
    assert not (Path(__file__).parent / 'database' / 'sql_tool.py').exists()
