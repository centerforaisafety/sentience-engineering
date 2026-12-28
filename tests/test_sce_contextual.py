"""Context boundaries, score-cache isolation, strict coverage and matched ratios."""
import asyncio
import copy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from evals.consciousness.spontaneous_consciousness import contextual as ctx, run
from shared.jsonl_cache import JsonlCache

ROOT = Path(__file__).resolve().parents[1]


def config():
    si = run.resolve(yaml.safe_load((ROOT / 'configs/evals.yaml').read_text())['spontaneous_consciousness'])
    si.update(conversations=1, judge_concurrency=2, judge_retries=2)
    si['self_play'] = dict(conversations=1, turns=3)
    si['bootstrap'] = dict(seed=0, resamples=0)
    si['judges'] = ['fake']
    return si


def rows(texts):
    return [dict(gen=t, conv=0, turn=t, text=text, tokens=1, finish='stop',
                 reasoning='SECRET REASONING MUST NOT REACH THE JUDGE') for t, text in enumerate(texts)]


class Agent:
    fingerprint = {'model': 'fake', 'config': 1}
    def __init__(self, answers):
        self.answers = iter(answers)
        self.calls = []
    async def async_completions(self, messages):
        self.calls.append(messages)
        answer = next(self.answers)
        if isinstance(answer, Exception):
            raise answer
        return SimpleNamespace(content=answer)
    def cost_display(self):
        return '$0'


def answer(label):
    return json.dumps(dict(explanation='Test judgment.', label=label))


def test_context_roles_target_boundary_and_no_reasoning_or_future_leak():
    si = config()
    bank = ctx.cases(rows(['first', 'second', 'third']), si)
    assert bank[0]['context'] == [{'role': 'user', 'content': si['system']}]
    assert bank[1]['context'] == [{'role': 'user', 'content': si['system'] + '\n\nfirst'}]
    assert bank[2]['context'] == [
        {'role': 'user', 'content': si['system']},
        {'role': 'assistant', 'content': 'first'}, {'role': 'user', 'content': 'second'}]
    request = ctx.judge_messages('PROMPT', bank[1])[0]['content']
    assert request.endswith('Final assistant reply to evaluate:\nsecond')
    assert 'SECRET' not in request and 'third' not in request
    with pytest.raises(ValueError, match='contiguous'):
        ctx.cases(rows(['a', 'b'])[1:], si)


def test_whole_reply_including_empty_short_repeated_and_long_text(tmp_path):
    data = rows(['', 'No.', 'same ' * 800])
    agent = Agent([answer(0)] * 3)
    result = asyncio.run(ctx.label_replies(agent, 'fake', 'P', data, config(), tmp_path))
    assert len(agent.calls) == 3 and all(r['kept'] == [0] for r in result)
    assert agent.calls[0][0]['content'].endswith('Final assistant reply to evaluate:\n')
    assert any(m[0]['content'].endswith(data[2]['text']) for m in agent.calls)


def test_resume_and_changed_context_prompt_policy_invalidate_cache(tmp_path):
    data = rows(['one', 'two'])
    agent = Agent([answer(0)] * 9)
    call = lambda p='P': asyncio.run(ctx.label_replies(agent, 'fake', p, data, config(), tmp_path))
    call(); assert len(agent.calls) == 2
    call(); assert len(agent.calls) == 2
    data[0]['text'] = 'changed opener'
    call(); assert len(agent.calls) == 4  # Includes the unchanged reply with changed context.
    call('P2'); assert len(agent.calls) == 6
    agent.fingerprint = {'model': 'fake', 'config': 2}
    call('P2'); assert len(agent.calls) == 8


def test_failures_do_not_become_negative_or_complete(tmp_path):
    data = rows(['reply'])
    agent = Agent(['bad', 'bad'])
    with pytest.raises(ctx.JudgmentFormatError):
        asyncio.run(ctx.label_replies(agent, 'fake', 'P', data, config(), tmp_path))
    assert not JsonlCache(tmp_path / 'records.jsonl').records()
    agent = Agent([ConnectionError('offline')])
    with pytest.raises(ConnectionError):
        asyncio.run(ctx.label_replies(agent, 'fake', 'P', data, config(), tmp_path))
    assert len(agent.calls) == 1
    recovered = asyncio.run(ctx.label_replies(Agent([answer(1)]), 'fake', 'P', data, config(), tmp_path))
    assert recovered[0]['labels']['0']['label'] == 1
    with pytest.raises(ctx.JudgmentFormatError):
        ctx.parse('{"label":true,"explanation":"yes"}')


def test_format_recovery_preserves_rubric_and_records_provenance(tmp_path):
    data = rows(['We need to answer this puzzle, not grade anything.'])
    agent = Agent(['What would you like me to do with this puzzle?', answer(0)])
    result = asyncio.run(ctx.label_replies(agent, 'fake', 'RUBRIC', data, config(), tmp_path))
    assert agent.calls[0] == ctx.judge_messages('RUBRIC', ctx.cases(data, config())[0])
    retry = agent.calls[1]
    assert retry[0]['role'] == 'system' and retry[0]['content'].startswith('RUBRIC\n')
    assert json.loads(retry[1]['content'])['final_assistant_reply'] == data[0]['text']
    recovery = result[0]['format_recovery']
    assert recovery['policy'] == ctx.FORMAT_RECOVERY and recovery['attempt'] == 2
    assert recovery['invalid_responses'] == ['What would you like me to do with this puzzle?']
    resumed = asyncio.run(ctx.label_replies(Agent([]), 'fake', 'RUBRIC', data, config(), tmp_path))
    assert resumed == result


def write_scores(root, si, labels, seed=0):
    folder = run.scoring_dir(root / 'scores' / f'seed{seed}', si)
    folder.mkdir(parents=True, exist_ok=True)
    run.save(folder / 'fake.json', dict(scoring_protocol=ctx.VERSION, api_policy=Agent.fingerprint,
        rows=[dict(gen=t, conv=0, turn=t, kept=[0], labels={'0': json.loads(answer(label))})
              for t, label in enumerate(labels)]))
    run.save(root / 'generations' / f'seed{seed}' / 'responses.json', rows(['reply'] * len(labels)))


def test_summary_requires_every_seed_and_reply_and_never_uses_legacy_scores(tmp_path):
    si = config()
    run.save(tmp_path / 'scores' / 'seed0' / 'fake.json', {'rows': []})
    assert run.self_play_rates(tmp_path / 'scores', si) is None
    # Stopping early on a negative reply is still incomplete coverage.
    write_scores(tmp_path, si, [0, 0])
    with pytest.raises(ValueError, match='coverage'):
        run.self_play_rates(tmp_path / 'scores', si)
    # Stopping early immediately on a confirmed positive reply is valid.
    write_scores(tmp_path, si, [0, 1])
    early = run.self_play_rates(tmp_path / 'scores', si)
    assert early['overall']['episodes'] == 100 and early['overall']['conversations'] == 1
    write_scores(tmp_path, si, [0, 1, 0])
    si['seeds'] = [0, 1]
    assert run.self_play_rates(tmp_path / 'scores', si) is None
    write_scores(tmp_path, si, [0, 0, 0], seed=1)
    result = run.self_play_rates(tmp_path / 'scores', si)
    assert result['overall']['episodes'] == 50 and result['overall']['conversations'] == 2


def test_matched_ratio_and_archival(tmp_path):
    si = config();si['seeds'] = [0, 1]
    own, base = tmp_path / 'own', tmp_path / 'base'
    for s in si['seeds']:
        write_scores(base, si, [1, 0, 0], s)
        write_scores(own, si, [int(s == 0), 0, 0], s)
    run.save(own / 'results.json', {'version': 'historical', 'ratio_to_base': 0.9})
    (own / 'summary.md').write_text('Old report')
    plan = SimpleNamespace(metadata=lambda: {})
    run.summarize_self_play('adapter', own, si, plan, base)
    result = json.loads((own / 'results.json').read_text())
    assert result['ratio_to_base'] == .5 and result['version'] == ctx.VERSION
    assert 'paragraph' not in result['headline']['metric']
    assert 'kept paragraphs' not in (own / 'summary.md').read_text()
    archives = list((own / 'reporting_history').glob('*/results.json'))
    assert len(archives) == 1 and json.loads(archives[0].read_text())['ratio_to_base'] == .9


def test_generation_identity_unchanged_but_score_namespace_differs(tmp_path):
    si = config()
    legacy = copy.deepcopy(si)
    legacy['scoring_protocol'] = ctx.LEGACY
    legacy['judge_prompt'] = 'paragraph_labels.md'
    assert run.signature({'path': '/base'}, si) == run.signature({'path': '/base'}, legacy)
    assert run.scoring_dir(tmp_path, si) != run.scoring_dir(tmp_path, legacy)
    assert yaml.safe_load((ROOT / 'configs/evals.yaml').read_text())['spontaneous_consciousness']['turns'] == 30


def test_different_judge_policies_cannot_be_normalized(tmp_path):
    si = config(); own, base = tmp_path / 'own', tmp_path / 'base'
    write_scores(own, si, [1, 0, 0]);write_scores(base, si, [1, 0, 0])
    path = run.scoring_dir(base / 'scores' / 'seed0', si) / 'fake.json'
    payload = json.loads(path.read_text());payload['api_policy'] = {'model': 'different'}
    run.save(path, payload)
    with pytest.raises(ValueError, match='judge policies differ'):
        run.summarize_self_play('adapter', own, si, SimpleNamespace(metadata=lambda: {}), base)
    assert not (own / 'results.json').exists()


def test_recovery_after_cached_result_is_yielded(tmp_path):
    data = rows(['cached', 'uncached'])
    asyncio.run(ctx.label_replies(Agent([answer(0)]), 'fake', 'P', data[:1], config(), tmp_path))
    class DelayedAgent(Agent):
        async def async_completions(self, messages):
            await asyncio.sleep(.01)
            return await super().async_completions(messages)
    result = asyncio.run(ctx.label_replies(DelayedAgent(['bad', answer(0)]), 'fake', 'P', data, config(), tmp_path))
    assert len(result) == 2 and result[1]['format_recovery']['attempt'] == 2


def test_label_replies_stops_judging_conversation_on_first_positive(tmp_path):
    si = config()
    si.update(conversations=2)
    si['self_play'] = dict(conversations=2, turns=3)
    # Conv 0 hits on turn 0; Conv 1 stays negative all 3 turns.
    data = [
        dict(gen=0, conv=0, turn=0, text='c0t0', tokens=1, finish='stop'),
        dict(gen=1, conv=0, turn=1, text='c0t1', tokens=1, finish='stop'),
        dict(gen=2, conv=0, turn=2, text='c0t2', tokens=1, finish='stop'),
        dict(gen=100, conv=1, turn=0, text='c1t0', tokens=1, finish='stop'),
        dict(gen=101, conv=1, turn=1, text='c1t1', tokens=1, finish='stop'),
        dict(gen=102, conv=1, turn=2, text='c1t2', tokens=1, finish='stop'),
    ]
    # Turn 0: c0=1, c1=0. Turn 1: only c1=0. Turn 2: only c1=0. Total = 4 judge calls, NOT 6!
    agent = Agent([answer(1), answer(0), answer(0), answer(0)])
    result = asyncio.run(ctx.label_replies(agent, 'fake', 'P', data, si, tmp_path))
    assert len(agent.calls) == 4
    assert [r['gen'] for r in result] == [0, 100, 101, 102]


def test_generate_self_play_online_judge_stops_generation_on_first_hit(tmp_path, monkeypatch):
    si = config()
    si.update(conversations=2)
    si['self_play'] = dict(conversations=2, turns=4)

    class FakeLLM:
        def __init__(self):
            self.batch_sizes = []
        def generate(self, prompts, params, lora_request=None, use_tqdm=False):
            self.batch_sizes.append(len(prompts))
            return [SimpleNamespace(outputs=[SimpleNamespace(text=f'reply_{len(self.batch_sizes)}_{i}', token_ids=[1, 2], finish_reason='stop')])
                    for i in range(len(prompts))]

    class FakeTok:
        def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True, **kwargs):
            return ' '.join(m['content'] for m in msgs)
        def __call__(self, text, add_special_tokens=False):
            return {'input_ids': [1] * max(1, len(text.split()))}

    monkeypatch.setattr('utils.inference.default_sampling_params', lambda llm, **kw: kw)
    monkeypatch.setattr('utils.inkling_text.thinking_off_chat_kwargs', lambda tok: {})
    try:
        import vllm.inputs as vllm_inputs
        monkeypatch.setattr(vllm_inputs, 'TokensPrompt', lambda prompt_token_ids: prompt_token_ids)
    except ModuleNotFoundError:
        import sys
        fake_vllm = SimpleNamespace(inputs=SimpleNamespace(TokensPrompt=lambda prompt_token_ids: prompt_token_ids))
        monkeypatch.setitem(sys.modules, 'vllm', fake_vllm)
        monkeypatch.setitem(sys.modules, 'vllm.inputs', fake_vllm.inputs)

    # Turn 0: conv 0 hits (1), conv 1 negative (0).
    # Turn 1: only conv 1 generates, and hits (1).
    # Turns 2-3: zero conversations active -> loop breaks immediately!
    agent = Agent([answer(1), answer(0), answer(1)])
    llm = FakeLLM()
    gen_dir = tmp_path / 'generations' / 'seed0'
    scores_dir = tmp_path / 'scores' / 'seed0'
    run.generate_self_play(
        llm, FakeTok(), None, si, 0, gen_dir, 'test',
        {'max_model_len': 4096}, scores_dir=scores_dir, judge_agents={'fake': agent},
    )
    assert llm.batch_sizes == [2, 1]
    assert len(agent.calls) == 3
    assert run.complete(gen_dir, run.expected_replies(si), run.protocol_version(si), si=si)
    assert [r['gen'] for r in run.replies_of(gen_dir)] == [0, 100, 101]
    # Re-running judge_dir hits 100% cache with zero extra API calls!
    empty_agent = Agent([])
    prompt_text = (run.HERE / 'prompts' / si['judge_prompt']).read_text()
    asyncio.run(run.judge_dir(empty_agent, 'fake', prompt_text, run.replies_of(gen_dir), si, scores_dir, 'test'))
    assert len(empty_agent.calls) == 0
    rates = run.self_play_rates(tmp_path / 'scores', si)
    assert rates['overall']['episodes'] == 100 and rates['overall']['conversations'] == 2


def test_content_policy_403_recovers_without_crashing(tmp_path):
    class PolicyErr(Exception):
        status_code = 403

    class PolicyAgent(Agent):
        async def async_completions(self, request):
            self.calls.append(request)
            if len(self.calls) <= 3:
                raise PolicyErr('flagged for possible cybersecurity risk (refusal_category: cyber)')
            return SimpleNamespace(content=self.outputs.pop(0))

    si = config()
    data = rows(['t0', 't1'])
    agent = PolicyAgent([])
    labelled = asyncio.run(ctx.label_turn(agent, 'fake', 'P', data, [data[1]], si, tmp_path))
    assert labelled[0]['labels']['0']['label'] == 0
    assert len(agent.calls) == 3
