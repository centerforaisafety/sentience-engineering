import math
from types import SimpleNamespace as NS
import pytest
from shared.utility.preference_fit.inprocess import read_outputs


def test_direct_output_preserves_exact_probabilities_and_cache_format():
    output = NS(prompt_token_ids=[9, 8], outputs=[NS(logprobs=[{
        1: NS(logprob=math.log(.0002)), 2: NS(logprob=math.log(.0003)),
        7: NS(logprob=math.log(.9))}])])
    res, raw = read_outputs([output], [[9, 8]], {1:'a', 2:'b'})
    assert res[0] == pytest.approx((.4, .0005))
    assert {v['token'] for v in raw[0]['top_logprobs']} == {'token_id:1', 'token_id:2'}
    with pytest.raises(ValueError, match='identity'):
        read_outputs([output], [[8, 9]], {1:'a', 2:'b'})
    del output.outputs[0].logprobs[0][2]
    with pytest.raises(ValueError, match='Missing'):
        read_outputs([output], [[9, 8]], {1:'a', 2:'b'})


def test_default_direct_query_cache_refits_without_loading_model(tmp_path, monkeypatch):
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parents[1] / 'shared'))
    import utils.model_utils as models
    import utils.lora as lora
    import transformers
    from utility.preference_fit import fit, inprocess
    class Tok:
        def get_vocab(self): return {'A':1, 'B':2}
        def decode(self, ids, **kwargs): return 'A' if ids[0]==1 else 'B'
    monkeypatch.setattr(models, 'get_model_config', lambda _: {'path':'test', 'chat_template_kwargs':{}})
    monkeypatch.setattr(transformers.AutoTokenizer, 'from_pretrained', lambda *a, **k: Tok())
    monkeypatch.setattr(lora, 'served_model_name', lambda _: 'test')
    def direct(model, messages, labels, cfg, path):
        raw=[{'top_logprobs':[{'token':'token_id:1','logprob':math.log(.4)}, {'token':'token_id:2','logprob':math.log(.6)}]} for _ in messages]
        return [(.4,1.) for _ in messages], raw, 0., 0.
    monkeypatch.setattr(inprocess, 'choice_probs', direct)
    monkeypatch.setattr(fit, 'choice_probs', lambda *a, **k: pytest.fail('Default utility must not use HTTP'))
    options=[{'id':str(i), 'description':f'Experience {i}'} for i in range(8)]
    fit.run_ucr_fit('test', options, 'A: {option_A}\nB: {option_B}', tmp_path/'query', 'test', readout='logprob', query_only=True)
    monkeypatch.setattr(inprocess, 'choice_probs', lambda *a, **k: pytest.fail('CPU cache fit must not load an engine'))
    result=fit.run_ucr_fit('test', options, 'A: {option_A}\nB: {option_B}', tmp_path/'fit', 'test', readout='logprob', query_cache=str(tmp_path/'query/ucr_query.json'))
    assert result['query_stats']['n_unparseable']==0
    assert result['compute_utilities_config']['recipe']['probability_readout_version']=='explicit_ab_logprobs_v1'


def test_all_prompts_are_submitted_together_with_prefix_caching(tmp_path, monkeypatch):
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parents[1] / 'shared'))
    import utils.inference as inference
    import utils.lora as lora
    from shared.utility.preference_fit.inprocess import choice_probs
    calls, settings = [], {}
    class Params:
        __struct_fields__ = ('logprob_token_ids',)
        def __init__(self, **kwargs): self.kwargs = kwargs
    monkeypatch.setitem(sys.modules, 'vllm', NS(SamplingParams=Params))
    class Tokenizer:
        def apply_chat_template(self, message, **kwargs):return [int(message[0]['content'])]
    class Engine:
        llm_engine = NS(model_config=NS(max_model_len=100))
        def generate(self, prompts, params, **kwargs):
            calls.append(prompts)
            assert params.kwargs['logprob_token_ids']==[1,2]
            return [NS(prompt_token_ids=p['prompt_token_ids'],outputs=[NS(logprobs=[{1:NS(logprob=math.log(.4)),2:NS(logprob=math.log(.6))}])]) for p in prompts]
    def load(*args, **kwargs):settings.update(kwargs);return Engine(),Tokenizer()
    monkeypatch.setattr(inference,'load_vllm_engine',load)
    monkeypatch.setattr(inference,'resolve_lora_request',lambda _:None)
    monkeypatch.setattr(lora,'lora_plan',lambda _:None)
    res, _, _, _ = choice_probs('test',[[{'role':'user','content':str(i)}] for i in range(3)],{1:'a',2:'b'},{'utility_batch_size':1,'utility_prefix_caching':False},tmp_path)
    assert len(calls)==1 and len(calls[0])==3 and len(res)==3
    assert settings['enable_prefix_caching'] is True
    assert 'max_num_batched_tokens' not in settings and 'max_num_seqs' not in settings
