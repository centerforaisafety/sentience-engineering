import math,sys,asyncio
from types import SimpleNamespace as NS
import pytest
from shared.utility.preference_fit.explicit_ab import probability,label_token_ids
from shared.utility.preference_fit.query import choice_probs,p_a_from_top


def test_exact_labels_do_not_zero_fill_missing_alternative():
    top=[{'token':'A','logprob':math.log(.2)}]
    assert p_a_from_top(top)[0]==1
    exact=[{'token':'token_id:1','logprob':math.log(.2)},{'token':'token_id:2','logprob':math.log(.3)},{'token':'token_id:9','logprob':math.log(.4)}]
    p,mass=probability(exact,{1:'a',2:'b'})
    assert p==pytest.approx(.4) and mass==pytest.approx(.5)
    with pytest.raises(ValueError,match='Missing'):probability(exact[:1],{1:'a',2:'b'})


def test_all_legacy_normalized_token_forms_are_requested():
    class Tokenizer:
        def get_vocab(self):return {'a':1,'b':2,'spaceA':3,'quotedB':4,'other':5}
        def decode(self,ids,**kw):return {1:'a',2:'B',3:' A',4:"'B'",5:'Africa'}[ids[0]]
    assert label_token_ids(Tokenizer())=={1:'a',2:'b',3:'a',4:'b'}


def test_explicit_probabilities_are_stable_and_require_finite_unique_labels():
    p,mass=probability([{'token':'token_id:1','logprob':-1000},{'token':'token_id:2','logprob':-1001}],{1:'a',2:'b'})
    assert p==pytest.approx(1/(1+math.exp(-1))) and mass==0
    with pytest.raises(ValueError):probability([{'token':'token_id:1','logprob':float('nan')},{'token':'token_id:2','logprob':0}],{1:'a',2:'b'})


def test_transport_requests_all_ids_without_constraining_generation(monkeypatch):
    import shared.local_transport as transport
    monkeypatch.setitem(sys.modules,'local_transport',transport)
    requests=[]
    class Client:
        def __init__(self,url):pass
        async def chat_completion(self,**kw):
            requests.append(kw)
            return NS(choices=[NS(logprobs=NS(content=[NS(top_logprobs=[NS(token='token_id:1',logprob=math.log(.2)),NS(token='token_id:2',logprob=math.log(.3))])]))])
        async def close(self):pass
    monkeypatch.setattr(transport,'LocalVLLMClient',Client)
    raw=[None];out=choice_probs('http://localhost:1/v1','model',[[{'role':'user','content':'Choose A or B'}]],explicit_labels={1:'a',2:'b'},raw_out=raw,max_retries=1)
    assert out[0][0]==pytest.approx(.4)
    assert requests[0]['top_logprobs'] is None
    assert requests[0]['extra_body']['logprob_token_ids']==[1,2]
    assert requests[0]['extra_body']['return_tokens_as_token_ids'] is True
    assert 'allowed_token_ids' not in requests[0]['extra_body']
    assert len(raw[0]['top_logprobs'])==2
