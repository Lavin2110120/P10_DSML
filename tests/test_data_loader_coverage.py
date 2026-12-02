"""Tests de branches ingestion/fichiers et chunking, sans appels réseau."""
import json
import zipfile

import pytest
from src.ingestion import data_loader as d


def test_normalization_chunk_boundaries_and_legacy_fields(caplog):
    assert d.normalize_text("A\r\n\tB\x00\u200b\n\n\nC") == "A\nB\n\nC"
    assert d._preferred_chunk_end("abc", 0, 3) == 3
    assert d.chunk_text("  \n ") == []
    assert d.chunk_text("one two three four five six seven", 10, 2)
    assert d.chunk_document({"content": "A sufficiently long legacy content string.", "source": "s"}, 18, 0)[0]["metadata"]["source"] == "s"
    assert d.chunk_document({"page_content": "A sufficiently long page content string."}, 20, 0)
    assert d.chunk_document({"unknown": "value"}) == []
    assert "aucun champ" in caplog.text
    with pytest.raises(ValueError): d._chunk_settings(0, 0)
    with pytest.raises(ValueError): d._chunk_settings(8, 8)


def test_chunk_documents_deduplicates_and_groups(caplog):
    records = [
        {"text": "First small section has enough content.", "source": "same"},
        {"text": "Second section also has enough content.", "source": "same"},
        {"text": "First small section has enough content.", "source": "duplicate"},
        "not a document",
        {"text": "tiny"},
    ]
    chunks = d.chunk_documents(records, chunk_size=100, overlap=5)
    assert len(chunks) >= 1
    assert all(item["text"] for item in chunks)
    assert d.chunk_documents([], 100, 0) == []


def test_pdf_xlsx_and_ocr_offline(monkeypatch, tmp_path):
    class Page:
        def __init__(self, text): self.text = text
        def get_text(self, mode): return self.text
    class PDF:
        def __enter__(self): return iter([Page(" page "), Page("")])
        def __exit__(self, *args): return False
    import sys
    from types import SimpleNamespace
    monkeypatch.setitem(sys.modules, "pymupdf", SimpleNamespace(open=lambda _: PDF()))
    monkeypatch.setattr(d, "_ocr_page", lambda page: " OCR text " if not page.text else "")
    docs = d._extract_pdf_text(tmp_path / "scan.pdf")
    assert [doc["text"].strip() for doc in docs] == ["page", "OCR text"]
    # Each non-empty page, including OCR output, keeps its one-based PDF page number.
    assert [doc["page"] for doc in docs] == [1, 2]
    monkeypatch.setitem(sys.modules, "pymupdf", SimpleNamespace(open=lambda _: (_ for _ in ()).throw(OSError("bad"))))
    with pytest.raises(RuntimeError, match="Unable to extract PDF"): d._extract_pdf_text(tmp_path / "bad.pdf")
    import pandas as pd
    monkeypatch.setattr(pd, "read_excel", lambda *args, **kwargs: {"Sheet": pd.DataFrame([{"A": 1, "B": None}, {"A": None, "B": None}])})
    rows = d._extract_xlsx(tmp_path / "data.xlsx")
    assert len(rows) == 1 and rows[0]["metadata"]["sheet"] == "Sheet"
    assert d._extract_xlsx_rows(tmp_path / "data.xlsx") == rows
    monkeypatch.setattr(pd, "read_excel", lambda *a, **kw: (_ for _ in ()).throw(ValueError("broken")))
    with pytest.raises(RuntimeError, match="Unable to read Excel"): d._extract_xlsx("broken.xlsx")


def test_file_loading_categories_validation_and_json(tmp_path, monkeypatch):
    root = tmp_path / "input"; (root / "forums").mkdir(parents=True)
    (root / "forums" / "a.txt").write_text("\ufeff NBA news ", encoding="utf-8")
    (root / "empty.txt").write_text("", encoding="utf-8")
    (root / "skip.csv").write_text("ignored", encoding="utf-8")
    docs = d.load_and_parse_files(root)
    assert len(docs) == 1 and docs[0]["category"] == "forums"
    single_file = tmp_path / "file.txt"
    single_file.write_text("supported text", encoding="utf-8")
    # The loader accepts a directory root; a file supplied as the root is not traversed.
    assert d._load_and_parse_files(single_file) == []
    with pytest.raises(FileNotFoundError): d.load_and_parse_files(tmp_path / "missing")
    output = d.save_processed_documents(docs, tmp_path / "processed" / "docs.json")
    assert d.load_processed_documents(output) == docs
    output.write_text(json.dumps([docs[0], {"text": ""}]), encoding="utf-8")
    assert len(d.load_processed_documents(output)) == 1
    output.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError): d.load_processed_documents(output)
    with pytest.raises(FileNotFoundError): d.load_processed_documents(tmp_path / "absent.json")


def test_zip_extraction_safe_and_traversal_rejected(tmp_path):
    safe = tmp_path / "ok.zip"
    with zipfile.ZipFile(safe, "w") as archive: archive.writestr("nested/doc.txt", "ok")
    dest = d.download_and_extract_zip(safe, tmp_path / "dest")
    assert (dest / "nested" / "doc.txt").read_text() == "ok"
    bad = tmp_path / "bad.zip"
    with zipfile.ZipFile(bad, "w") as archive: archive.writestr("../escape.txt", "no")
    with pytest.raises(ValueError, match="Unsafe path"): d.download_and_extract_zip(bad, tmp_path / "unsafe")
