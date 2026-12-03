"""Deployment-preparation regressions with local fakes (no external AI calls)."""
import httpx
from fastapi.testclient import TestClient
from legalrag.app.main import create_app
from legalrag.app.service import ChatService
from legalrag.app.retrieval import MultiCategoryRetriever
from legalrag.generation.client import OpenRouterClient, OpenRouterError
from legalrag.app.pdf import build_pdf

CID = 'constitution/constitution_of_india/581'
class Retriever:
    def __init__(self): self.queries = []
    def search(self, query):
        self.queries.append(query)
        return [(CID, .5, {'category':'constitution'})]
    def related_cases(self, query, k): return []
class Store:
    def get_many(self, ids):
        return {CID: {'source_doc':'constitution_of_india','section':'21','original_text':'No person shall be deprived of his life or personal liberty except according to procedure established by law.'}}
class Generator:
    def __init__(self, fail=False): self.fail = fail; self.calls = []
    def generate(self, messages):
        self.calls.append(messages)
        if self.fail: raise OpenRouterError('SECRET SHOULD NOT LEAK')
        return '**Answer** — The text states a protection. [S1]'

def make(fail=False):
    gen=Generator(fail)
    retriever=Retriever()
    return TestClient(create_app(chat_service=ChatService(retriever,Store(),gen))),gen,retriever

def test_opt_in_outage_preserves_evidence_without_claims():
    client,gen,_=make(True)
    r=client.post('/chat',json={'question':'Article 21','allow_retrieval_only':True})
    assert r.status_code==200
    data=r.json()
    assert data['generation_status']=='retrieval_only'
    assert data['used_count']==0 and len(data['evidence'])==1
    assert not data['citation_validation']['valid'] and 'SECRET' not in r.text
    assert 'Search results only' in ' '.join(data['limitations'])

def test_export_snapshot_does_not_generate_again():
    client,gen,_=make()
    data=client.post('/chat',json={'question':'Article 21'}).json()
    r=client.post('/report/pdf',json=data)
    assert r.status_code==200 and r.content.startswith(b'%PDF')
    assert len(gen.calls)==1
    assert b'**Answer**' not in r.content
    assert b'Answer - The text' in r.content

def test_upload_limits_and_case_context():
    client,gen,retriever=make()
    assert client.post('/case/extract',content=b'case',headers={'Content-Type':'application/zip'}).status_code==415
    assert client.post('/case/extract',content=b'%PDF-invalid',headers={'Content-Type':'application/pdf'}).status_code==400
    assert client.post('/case/extract',content=b'x'*(5*1024*1024+1),headers={'Content-Type':'text/plain'}).status_code==413
    data=client.post('/case/extract',content=b'A tenant disputes an eviction.',headers={'Content-Type':'text/plain'}).json()
    assert data['text']=='A tenant disputes an eviction.'
    r=client.post('/chat',json={'question':'What issues arise?','case_context':data['text']})
    assert r.status_code==200
    assert 'untrusted facts, not legal authority' in gen.calls[-1][-1]['content']
    assert data['text'] in retriever.queries[-1]

def test_explicit_constitutional_lookup_avoids_unrelated_acts():
    class R:
        def __init__(self, cat): self.cat=cat
        def search(self,q): return [(self.cat+'/doc/0',.2,{'category':self.cat})]
    multi=MultiCategoryRetriever({c:R(c) for c in ('acts','constitution','judgments')})
    assert [x[2]['category'] for x in multi.search('Explain Article 21 of the Constitution')]==['constitution','judgments']
    assert 'acts' in [x[2]['category'] for x in multi.search('Compare Article 21 of the Constitution with Section 66C of the IT Act')]

def test_bounded_retry_and_sanitized_errors(monkeypatch,caplog):
    import legalrag.generation.client as module
    monkeypatch.setattr(module.time,'sleep',lambda _:None)
    calls=[]
    def handler(request):
        calls.append(request)
        if len(calls)<3: return httpx.Response(503,json={'error':{'message':'SECRET-RESPONSE'}})
        return httpx.Response(200,json={'choices':[{'message':{'content':'OK'}}]})
    client=OpenRouterClient({'generation':{'model':'first:free','fallback_model':'second:free','retry_rounds':1}},api_key='SECRET-KEY',http_client=httpx.Client(transport=httpx.MockTransport(handler)))
    assert client.generate([{'role':'user','content':'q'}])=='OK'
    assert len(calls)==3 and 'SECRET' not in caplog.text

def test_favicon_available():
    client,_,_=make()
    assert client.get('/favicon.ico').status_code==200

def test_followup_preserves_topic_across_turns():
    query=ChatService._retrieval_query('What are the exceptions?', [{'role':'user','content':'Explain Article 21 of the Constitution'},{'role':'user','content':'Explain further'}])
    assert 'Article 21' in query and 'exceptions' in query
