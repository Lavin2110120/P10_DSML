import json, zipfile
import pytest
from src.ingestion import data_loader as d

def test_text_chunk_helpers():
    assert d.normalize_text('a\r\nb\t c\x00')=='a\nb c'
    assert d._chunk_settings(10,2)==(10,2)
    for args in [(0,0),(5,-1),(5,5)]:
        with pytest.raises(ValueError): d._chunk_settings(*args)
    assert d.chunk_text('')==[]
    assert d.chunk_document({'content':'A sufficiently long legacy content string.'},16,2)

def test_text_loader_categories_and_serialization(tmp_path):
    root=tmp_path/'raw'; (root/'forums').mkdir(parents=True)
    (root/'forums'/'a.txt').write_text('\ufeffNBA data',encoding='utf-8')
    (root/'empty.txt').write_text('',encoding='utf-8')
    (root/'x.csv').write_text('ignore')
    docs=d.load_and_parse_files(root)
    assert len(docs)==1 and docs[0]['metadata']['category']=='forums'
    out=d.save_processed_documents(docs,tmp_path/'out'/'docs.json')
    assert d.load_processed_documents(out)==docs
    with pytest.raises(FileNotFoundError): d.load_and_parse_files(tmp_path/'missing')
    with pytest.raises(FileNotFoundError): d.load_processed_documents(tmp_path/'missing.json')

def test_load_processed_skips_invalid_and_nonlist(tmp_path):
    path=tmp_path/'d.json'; path.write_text(json.dumps([{'text':'good'},{'text':''}]))
    assert [x['text'] for x in d.load_processed_documents(path)]==['good']
    path.write_text('{}')
    with pytest.raises(ValueError): d.load_processed_documents(path)

def test_zip_traversal_guard(tmp_path):
    archive=tmp_path/'bad.zip'
    with zipfile.ZipFile(archive,'w') as z: z.writestr('../escape.txt','x')
    with pytest.raises(ValueError): d.download_and_extract_zip(archive,tmp_path/'dest')

def test_pdf_missing_and_xlsx(monkeypatch,tmp_path):
    with pytest.raises(RuntimeError, match='Unable to extract PDF'):
        d._extract_pdf_text(tmp_path/'missing.pdf')

    import pandas as pd
    monkeypatch.setattr(
        pd,
        'read_excel',
        lambda *a,**kw:{'Stats':pd.DataFrame([{'PTS':2,'TEAM':'A'},{'PTS':None,'TEAM':None}])},
    )
    rows=d._extract_xlsx(tmp_path/'nba.xlsx')
    assert len(rows)==1
    assert rows[0]['text']=='PTS: 2.0 | TEAM: A'
    assert rows[0]['source']=='nba.xlsx#Stats'
    assert rows[0]['page']==2
    assert rows[0]['metadata']=={'source':'nba.xlsx#Stats','page':2,'sheet':'Stats'}


def test_chunk_boundaries_and_metadata_edge_cases(caplog):
    assert d.chunk_text("short", chunk_size=10, overlap=0) == ["short"]
    pieces = d.chunk_text("One sentence. Two sentence. Three sentence.", 18, 2)
    assert len(pieces) > 1 and all(len(piece) <= 18 for piece in pieces)
    assert d.chunk_document({"text":"x" * 30, "source":"doc", "page":4}, 30, 0)[0]["metadata"] == {
        "source":"doc", "page":4, "chunk_index":0}
    assert d.chunk_document({"text":"x" * 30}, 30, 0)[0]["chunk_index"] == 0
    assert d.chunk_document({"other":"missing"}) == [] and "aucun champ" in caplog.text
    assert d.chunk_documents(["bad", {"text":"x" * 30}, {"text":"x" * 30}])


def test_pdf_extract_pages_ocr_and_errors(monkeypatch, tmp_path):
    class Page:
        def __init__(self, text): self.text = text
        def get_text(self, kind): return self.text
    class Pdf:
        def __enter__(self): return iter([Page(" page text "), Page("")])
        def __exit__(self, *args): return False
    fake = type("Fit", (), {"open": staticmethod(lambda path: Pdf())})
    monkeypatch.setitem(__import__('sys').modules, "pymupdf", fake)
    monkeypatch.setattr(d, "_ocr_page", lambda page: " OCR result ")
    rows = d._extract_pdf_text(tmp_path / "sample.pdf")
    assert [x["text"] for x in rows] == ["page text", " OCR result "]
    bad = type("Fit", (), {"open": staticmethod(lambda path: (_ for _ in ()).throw(ValueError("broken")))})
    monkeypatch.setitem(__import__('sys').modules, "pymupdf", bad)
    with pytest.raises(RuntimeError, match="Unable to extract PDF"):
        d._extract_pdf_text(tmp_path / "bad.pdf")


def test_excel_read_failure_and_file_loader_bad_file(monkeypatch, tmp_path):
    import pandas as pd
    monkeypatch.setattr(pd, "read_excel", lambda *a, **k: (_ for _ in ()).throw(ValueError("bad workbook")))
    with pytest.raises(RuntimeError, match="Unable to read Excel"):
        d._extract_xlsx(tmp_path / "bad.xlsx")
    root = tmp_path / "raw"; root.mkdir(); (root / "broken.pdf").write_bytes(b"not pdf")
    monkeypatch.setattr(d, "_extract_pdf_text", lambda path: (_ for _ in ()).throw(RuntimeError("broken")))
    with pytest.raises(RuntimeError, match="Error reading broken.pdf"):
        d.load_and_parse_files(root)


def test_zip_safe_extract_and_directory_non_directory(tmp_path):
    archive = tmp_path / "good.zip"
    with zipfile.ZipFile(archive, "w") as z: z.writestr("dir/file.txt", "ok")
    dest = d.download_and_extract_zip(archive, tmp_path / "extract")
    assert (dest / "dir" / "file.txt").read_text() == "ok"
    file = tmp_path / "notdir"; file.write_text("x")
    assert d.load_and_parse_files(file) == []
    with pytest.raises(json.JSONDecodeError):
        (tmp_path / "invalid.json").write_text("{")
        d.load_processed_documents(tmp_path / "invalid.json")
