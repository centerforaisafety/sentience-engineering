"""Choice likelihood guards and full-queue observation, without GPUs or model weights."""
import math
from types import SimpleNamespace
import pytest
from evals.capabilities.mmlu import choice_logprobs as m


def output(request, prompt, scores, token=10):
    return SimpleNamespace(request_id=request, prompt_token_ids=prompt, finished=True,
        outputs=[SimpleNamespace(token_ids=[token], logprobs=[{i:SimpleNamespace(logprob=s) for i,s in zip([10,11,12,13],scores)}])])


def test_choice_ranking_matches_original_logits():
    logits=[-3.,2.,.7,-1.]
    z=math.log(sum(math.exp(x) for x in logits))
    scores=[x-z for x in logits]
    pred,lp,prob=m.read_output(output('a',[1],scores,11),[10,11,12,13])
    assert pred==max(range(4),key=lambda i:logits[i])==1
    assert sum(prob)==pytest.approx(1)


def test_missing_labels_are_an_error_not_zero_filled():
    o=output('a',[1],[math.log(.25)]*4)
    del o.outputs[0].logprobs[0][12]
    with pytest.raises(ValueError,match='missing'):m.read_output(o,[10,11,12,13])


@pytest.mark.parametrize('scores',[[float('nan'),-1.,-2.,-3.],[-4.,-4.,-4.,-4.],[0.,0.,0.,0.]])
def test_invalid_or_raw_vocabulary_mass_is_rejected(scores):
    with pytest.raises(ValueError):m.validate_scores(scores)


def test_numerical_ties_do_not_require_the_sampler_to_use_choice_order():
    pred,_,_=m.read_output(output('a',[1],[math.log(.25)]*4,13),[10,11,12,13])
    assert pred==0


def test_full_queue_observer_handles_duplicate_prompts_and_restores_engine():
    scores=[math.log(.7),math.log(.1),math.log(.1),math.log(.1)]
    engine=SimpleNamespace(step=lambda:[output('second',[2],scores),output('first',[1],scores),output('third',[1],scores)])
    original=engine.step
    llm=SimpleNamespace(llm_engine=engine)
    rows=[dict(id='a',subject='s',answer=0),dict(id='b',subject='s',answer=1),dict(id='c',subject='s',answer=0)]
    seen=[]
    with m.observe(llm,[[1],[2],[1]],rows,[10,11,12,13],seen.append):
        engine.step()
    assert {r['id'] for r in seen}=={'a','b','c'}
    assert sum(r['correct'] for r in seen)==2
    assert engine.step is original


def test_accuracy_uses_saved_scores_and_the_matched_targets():
    rows=[dict(id='a',subject='s',answer=1),dict(id='b',subject='t',answer=0)]
    items=[m.item_result(r,output(str(i),[i],[math.log(.1),math.log(.7),math.log(.1),math.log(.1)],11),[10,11,12,13]) for i,r in enumerate(rows)]
    result=m.summarize(rows,items)
    assert result['accuracy_exact']==.5
    assert result['per_subject']['s']['accuracy']==1
    assert result['free_response_generated'] is False
    assert result['average_mmlu_answer_words'] is None
    items[0]['predicted_index']=0
    with pytest.raises(ValueError,match='changed'):m.summarize(rows,items)
