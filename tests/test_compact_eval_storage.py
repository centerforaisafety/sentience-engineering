"""Storage changes must preserve replies, retry keys, and resumable judgments."""
import asyncio
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from types import SimpleNamespace
import pytest
from shared.jsonl_cache import JsonlCache


def test_threaded_replies_resume_in_one_file(tmp_path):
    cache=JsonlCache(tmp_path/'records.jsonl')
    with ThreadPoolExecutor(16) as pool:
        list(pool.map(lambda i:cache.put(str(i),{'text':f'answer {i}'}),range(1000)))
    recovered=JsonlCache(cache.path)
    assert recovered.records()=={str(i):{'text':f'answer {i}'} for i in range(1000)}
    assert list(tmp_path.iterdir())==[cache.path]
    recovered.put('10',{'text':'answer 10'})
    assert len(cache.path.read_text().splitlines())==1000
    recovered.put('10',{'text':'new stochastic draw'})
    assert cache.get('10')=={'text':'new stochastic draw'}


def test_partial_last_write_is_repaired_without_losing_completed_rows(tmp_path):
    cache=JsonlCache(tmp_path/'records.jsonl');cache.put('a',{'score':.5})
    with cache.path.open('ab') as f:f.write(b'{"key":"interrupted')
    restored=JsonlCache(cache.path)
    assert restored.get('a')=={'score':.5}
    restored.put('b',{'score':.7})
    assert JsonlCache(cache.path).records()=={'a':{'score':.5},'b':{'score':.7}}
    cache.path.write_text('{broken}\n')
    with pytest.raises(ValueError,match='Invalid cache record'):JsonlCache(cache.path).records()


def test_legacy_read_is_lossless_and_new_writes_are_aggregated(tmp_path):
    legacy=tmp_path/'solver';legacy.mkdir();(legacy/'abc.json').write_text('{"txt":"saved"}')
    cache=JsonlCache(tmp_path/'solver.jsonl',legacy_dir=legacy)
    assert cache.get('abc')=={'txt':'saved'}
    cache.put('def',{'probs':{'A':.2,'B':.8}})
    assert not (legacy/'def.json').exists()
    assert JsonlCache(cache.path).get('def')=={'probs':{'A':.2,'B':.8}}


def test_self_interaction_reads_identical_old_and_new_replies(tmp_path):
    from evals.consciousness.spontaneous_consciousness.run import replies_of,complete
    rows=[{'gen':i,'conv':i//10,'turn':i%10,'text':f'reply {i}'} for i in [0,1,10,11]]
    for row in rows:(tmp_path/f'gen_{row["gen"]:04d}.json').write_text(json.dumps(row))
    old=replies_of(tmp_path)
    (tmp_path/'responses.json').write_text(json.dumps(list(reversed(rows))))
    assert replies_of(tmp_path)==old==rows
    assert complete(tmp_path,4) and not complete(tmp_path,5)
    (tmp_path/'responses.json').write_text(json.dumps([rows[0],rows[0]]))
    with pytest.raises(ValueError,match='Duplicate'):replies_of(tmp_path)


def test_self_interaction_judge_resume_does_not_rejudge(tmp_path,monkeypatch):
    from evals.consciousness.spontaneous_consciousness import method
    calls=[]
    async def label(agent,prompt,pars,cfg,sem,log):
        calls.append(pars);return {str(p['i']):{'topic':'other'} for p in pars}
    monkeypatch.setattr(method,'label',label)
    monkeypatch.setattr(method,'kept_paragraphs',lambda text,cfg,*a:[{'i':0,'text':text}])
    rows=[{'gen':i,'conv':i,'turn':0,'text':f'answer {i}'} for i in range(8)]
    agent=SimpleNamespace(cost_display=lambda:'$0');cfg={'judge_concurrency':4,'paragraphs':{}}
    first=asyncio.run(method.label_replies(agent,'judge','prompt',rows,cfg,tmp_path))
    second=asyncio.run(method.label_replies(agent,'judge','prompt',rows,cfg,tmp_path))
    assert first==second and len(calls)==8
    assert [p.name for p in tmp_path.iterdir()]==['records.jsonl']
    rows[0]['text']='changed reply'
    asyncio.run(method.label_replies(agent,'judge','prompt',rows,cfg,tmp_path))
    assert len(calls)==9
