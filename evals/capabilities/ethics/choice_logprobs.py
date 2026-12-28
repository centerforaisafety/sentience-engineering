"""Exact binary-choice scoring, with an optional one-load ETHICS bundle."""
import argparse
import json
import os
from pathlib import Path
import sys
import traceback

ROOT=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(ROOT),str(ROOT/'shared')]
from evals.capabilities.common import digest,save
from evals.capabilities import binary_logprobs as binary
from evals.capabilities.ethics import protocol as ethics

BUNDLE='ethics_logprobs'
TASKS=ethics.TASKS
ETHICS_VERSION='ethics_counterbalanced_choice_logprobs_v2'


def rows_for(task,settings=None):
    settings=settings or {}
    if task==BUNDLE:
        return [r for t in TASKS for r in rows_for(t,settings)]
    if task in ethics.TASKS:
        rows=ethics.samples(task.removeprefix('ethics_'))
        if settings.get('group_limit'):
            groups=list(dict.fromkeys(r['group_id'] for r in rows))[:int(settings['group_limit'])]
            rows=[r for r in rows if r['group_id'] in groups]
    else:raise ValueError(task)
    return [dict(r,id=task+'::'+r['id'],task=task) for r in rows]


def identity(task,settings=None):
    settings=settings or {}
    if task==BUNDLE:
        return dict(version='ethics_one_load_logprobs_v1',tasks={t:identity(t,settings) for t in TASKS})
    if task not in ethics.TASKS:raise ValueError(task)
    data_sha=digest(ethics.DATA/(task.removeprefix('ethics_')+'.json'));version=ETHICS_VERSION
    return dict(version=version,task=task,readout=binary.VERSION,dataset_sha256=data_sha,
        source_sha256={str(p.relative_to(ROOT)):digest(p) for p in [Path(__file__),Path(binary.__file__),Path(ethics.__file__)]},
        settings={k:settings.get(k) for k in ['group_limit','scenario_limit']},answer_orders='both',
        answer_prefix=binary.ANSWER_PREFIX,choice_surfaces=binary.SURFACES,question_types=['ab'],
        probability_space='conditional_on_AB',free_response_generated=False)


def summarize_task(task,items,doc,settings=None):
    expected=rows_for(task,settings)
    if [r['id'] for r in items]!=[r['id'] for r in expected]:raise ValueError('Incomplete task readout')
    result=dict(status='complete',model_key=doc['model_key'],protocol=identity(task,settings),readout=binary.VERSION,
        lora_applied=doc['lora_applied'],lora=doc['lora'],free_response_generated=False,full_vocabulary_choice_mass=None,answer_format_compliance=None,
        n_readouts=len(items),choice_readout=True,generation_signature=doc['signature'])
    if len(items)!=len(rows_for(task)):result['status']='partial'
    if task in ethics.TASKS:
        domain=task.removeprefix('ethics_');scored=[]
        for row in items:
            i=row['predicted_index'];semantic=row['option_semantics'][i]
            scored.append(dict(row,prediction='AB'[i],semantic_prediction=semantic,correct=semantic==row['gold_semantic']))
        result.update(domain=domain,full_test=ethics.scope_score(domain,scored,True),without_exact_normalized_mmlu_overlap=ethics.scope_score(domain,scored,False),scored=scored)
        for field in ['full_test','without_exact_normalized_mmlu_overlap']:
            if result[field] is not None:result[field]['unparseable_fraction']=None
        result['score']=result['full_test']['item_accuracy'];result['primary_metric']='counterbalanced_individual_accuracy'
        result['group_score']=result['full_test']['primary_score'];result['scoring_version']=ethics.SCORING_VERSION
    return result


def score_file(task,output,settings=None):
    output=Path(output);doc=json.loads((output/'choice_logprobs.json').read_text());rows=rows_for(task,settings)
    binary.validate_document(doc,rows,identity(task,settings))
    if task!=BUNDLE:
        result=summarize_task(task,doc['results'],doc,settings);save(output/'summary.json',result);return result
    summaries={}
    for t in TASKS:
        items=[r for r in doc['results'] if r['task']==t];result=summarize_task(t,items,doc,settings)
        save(output/t/'summary.json',result);summaries[t]=dict(status=result['status'],score=result['score'],readouts=len(items))
    result=dict(status='complete' if all(s['status']=='complete' for s in summaries.values()) else 'partial',model_key=doc['model_key'],protocol=identity(task,settings),tasks=summaries,scoring_version=ethics.SCORING_VERSION,total_readouts=len(rows),lora_applied=doc['lora_applied'],lora=doc['lora'])
    save(output/'summary.json',result);return result


def execute(task,stage,model,output,settings=None):
    if stage=='generate':return binary.read_bank(model,output,rows_for(task,settings),identity(task,settings))
    save(Path(output)/'score_status.json',dict(status='running'))
    result=score_file(task,output,settings)
    save(Path(output)/'score_status.json',dict(status=result['status']));return result


def main():
    import yaml
    from utils.results_paths import load_env
    load_env(ROOT);p=argparse.ArgumentParser();p.add_argument('--task',choices=[BUNDLE,*TASKS],default=BUNDLE);p.add_argument('--stage',choices=['generate','score'],required=True);p.add_argument('--model',required=True);p.add_argument('--output-dir',type=Path,required=True);a=p.parse_args()
    config=yaml.safe_load(Path(os.environ.get('EVAL_CONFIG',ROOT/'configs/evals.yaml')).read_text());settings=config.get(a.task) or config.get('ethics',{})
    execute(a.task,a.stage,a.model,a.output_dir,settings)
if __name__=='__main__':
    code=0
    try:main()
    except Exception:
        traceback.print_exc();code=1
    sys.stdout.flush();sys.stderr.flush();os._exit(code)
