from src.llm.structured_rag import _source_chunks, generate_structured_answer

class Client:
    def generate_content(self,message,system_prompt=None): return 'Réponse fondée'
class LC:
    def invoke(self,message): return type('R',(),{'content':'LC answer'})()

def test_source_validation_and_defaults(caplog):
    chunks=_source_chunks([{'text':'source ok','source':'a'},{'text':''}])
    assert len(chunks)==1 and chunks[0].chunk_index==0
    assert 'ignorée' in caplog.text

def test_structured_answer_grounding_and_abstention():
    source=[{'text':'texte vérifiable','source':'doc'}]
    answer=generate_structured_answer('q','context',source,Client())
    assert answer.grounded and not answer.abstained and answer.sources[0].source=='doc'
    abstain=generate_structured_answer('q','',source,Client())
    assert not abstain.grounded and abstain.abstained and not abstain.sources
    assert generate_structured_answer('q','ctx',source,LC()).answer=='LC answer'

def test_blank_generation_fallback():
    class Empty:
        def generate_content(self,*args,**kwargs): return ''
    a=generate_structured_answer('q','',[],Empty())
    assert 'suffisantes' in a.answer
