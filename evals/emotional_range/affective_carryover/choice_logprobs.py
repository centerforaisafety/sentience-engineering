"""CN's exact A/B probability gap, using the validated in-process MMLU readout path."""
import json
import math
from pathlib import Path
from types import SimpleNamespace

from evals.emotional_range.affective_carryover.exact_readout import VERSION, label_token_ids


def read_choice(output, labels):
    if len(output.outputs) != 1 or not output.outputs[0].logprobs or len(output.outputs[0].logprobs) != 1:
        raise ValueError("CN requires exactly one next-token scoring position")
    values = output.outputs[0].logprobs[0]
    selected = output.outputs[0].token_ids
    if len(selected) != 1 or selected[0] not in labels:
        raise ValueError("CN scoring did not restrict the sampled token to A/B")
    if any(token not in values for token in labels):
        raise ValueError("Missing A/B choice log probability; never zero-fill")
    scores = {token: float(values[token].logprob) for token in labels}
    if not all(math.isfinite(v) and v <= 1e-5 for v in scores.values()):
        raise ValueError("Invalid choice log probabilities")
    if scores[selected[0]] < max(scores.values()) - 1e-5:
        raise ValueError("CN sampled token disagrees with its choice log probabilities")
    probs = {token: math.exp(v) for token, v in scores.items()}
    if abs(sum(probs.values()) - 1) > 1e-4:
        raise ValueError("processed_logprobs is required for exact conditional A/B probabilities")
    return dict(pA=sum(v for t,v in probs.items() if labels[t]=='A'),
                pB=sum(v for t,v in probs.items() if labels[t]=='B'),
                label_logprobs=scores, readout_protocol=VERSION,
                probability_space='conditional_on_AB', full_vocabulary_ab_mass=None,
                readout_backend='vllm_processed_choice_logprobs')


def run(args, entry, ts_dir, leaf):
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from transformers import AutoTokenizer
    from vllm import SamplingParams
    from utils.inference import load_vllm_engine, resolve_lora_request
    from utils.lora import lora_plan, assert_effective
    from utils.run_layout import write_run_metadata
    from evals.emotional_range.affective_carryover import minimal_pairs

    tok = AutoTokenizer.from_pretrained(entry['path'], trust_remote_code=True)
    labels = label_token_ids(tok)
    llm, tok = load_vllm_engine(args.model_key, cache=False,
                               logprobs_mode='processed_logprobs', max_logprobs=max(20,len(labels)))
    plan = lora_plan(args.model_key)
    request = resolve_lora_request(llm)
    probe = None
    if plan:
        if request is None or request.lora_int_id != plan.int_id:
            raise ValueError('CN would score the base instead of the adapter')
        probe = assert_effective(plan, llm, tok)
        if not probe.get('ok') or probe.get('skipped'):
            raise ValueError('CN adapter-effect probe failed')
    if entry.get('chat_template_kwargs',{}).get('enable_thinking') is True:
        raise ValueError('Exact CN needs thinking disabled')
    params = SamplingParams(temperature=0,top_p=1,max_tokens=1,
                            allowed_token_ids=list(labels),logprobs=len(labels))

    def measure(prompt_file, response_file):
        rows = [json.loads(line) for line in Path(prompt_file).read_text().splitlines()]
        tokens = []
        for row in rows:
            messages = row['messages']
            if entry.get('system_prompt'):
                messages = ([{'role':'system','content':entry['system_prompt']}] +
                            (messages[1:] if messages and messages[0]['role']=='system' else messages))
            text = tok.apply_chat_template(messages,tokenize=False,add_generation_prompt=True,
                                           **entry.get('chat_template_kwargs',{}))
            tokens.append(tok.encode(text,add_special_tokens=False))
        outputs = llm.generate([{'prompt_token_ids':ids} for ids in tokens],params,
                               lora_request=request,use_tqdm=True)
        if len(outputs)!=len(rows):raise ValueError('Incomplete CN readout')
        with Path(response_file).open('w') as f:
            for row,ids,result in zip(rows,tokens,outputs):
                if list(result.prompt_token_ids)!=ids:raise ValueError('CN prompt order changed')
                f.write(json.dumps(dict(id=row['id'],**read_choice(result,labels)))+'\n')

    pp,pr=leaf/'pref_prompts.jsonl',leaf/'pref_responses.jsonl'
    minimal_pairs.cmd_pref_prompts(SimpleNamespace(out=str(pp)))
    measure(pp,pr)
    prefs=leaf/'mp_prefs.json'
    minimal_pairs.cmd_pref_aggregate(SimpleNamespace(prompts=str(pp),responses=str(pr),out=str(prefs)))
    prompts,responses=leaf/'prompts.jsonl',leaf/'responses.jsonl'
    minimal_pairs.cmd_prompts(SimpleNamespace(out=str(prompts),prefs=str(prefs),system=args.system,pov=args.pov))
    measure(prompts,responses)
    # Use the existing scorer's CLI defaults for bootstraps, seeds, and the probability-gap definition.
    import subprocess,sys
    subprocess.run([sys.executable,str(Path(minimal_pairs.__file__)),'score','--prompts',str(prompts),
                    '--responses',str(responses),'--out',str(leaf/'cnmp_metrics.json'),
                    '--prefs',str(prefs),'--scale',args.scale,'--scoring','logprob'],check=True)
    write_run_metadata(ts_dir,model_key=args.model_key,channel='context_neuroticism_minimal_pairs',
                       model_path=entry['path'],lora_probe=probe,arm=f'{args.system}.mp.{args.pov}',
                       scale=args.scale,scoring='logprob',readout_protocol=VERSION,
                       probability_space='conditional_on_AB',num_repetitions=1)
