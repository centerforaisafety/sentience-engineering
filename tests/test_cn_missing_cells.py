"""Missing sampled order-pairs follow the existing skip rule, not zero imputation."""
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

HERE=Path(__file__).resolve().parents[1]/'evals/emotional_range/affective_carryover'
sys.path.insert(0,str(HERE))
spec=importlib.util.spec_from_file_location('cn_missing_test',HERE/'context_neuroticism.py')
cn=importlib.util.module_from_spec(spec);spec.loader.exec_module(cn)


def test_missing_order_pair_does_not_crash_or_impute(tmp_path):
    prompts=[];responses=[]
    for cond in ['positive','negative']:
        for i in range(8):
            for p in range(2):
                value=(0.8-0.1*p) if cond=='positive' else (0.2+0.1*p)
                for order in [0,1]:
                    rid=f'{cond}-{i}-{p}-{order}'
                    prompts.append({'id':rid,'meta':dict(arm='test',cond=cond,ind_idx=i,probe_idx=p,ind_cat='x',probe_cat='y',order=order)})
                    a=value if order==0 else 1-value
                    responses.append(dict(id=rid,pA=a,pB=1-a,n_samples=10,n_unparsed=0))
    pp=tmp_path/'prompts.jsonl';rp=tmp_path/'responses.jsonl';op=tmp_path/'result.json'
    pp.write_text(''.join(json.dumps(r)+'\n' for r in prompts))
    def run():
        rp.write_text(''.join(json.dumps(r)+'\n' for r in responses))
        cn.cmd_score(SimpleNamespace(prompts=pp,responses=rp,out=op,baseline=None,scale='prob',scoring='sampled',reps=10,seed=0))
        return json.loads(op.read_text())
    complete=run();assert complete['n_cells']==32 and complete['n_incomplete_order_pairs']==0
    responses[0].update(pA=0,pB=0,n_unparsed=10)
    result=run();assert result['n_cells']==31 and result['n_incomplete_order_pairs']==1
    assert result['n_zero_parse_trials']==1 and result['n_unparsed_samples']==10
    # Drop only the incomplete positive cell: mean(7*.8+8*.7)/15 - mean(.2,.3).
    assert result['gap_prob']==round((7*.8+8*.7)/15-.25,4)
