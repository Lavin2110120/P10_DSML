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
