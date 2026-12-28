"""Untruncated raw A/B probabilities, retaining the legacy token-normalization rule."""
import math

VERSION = 'explicit_ab_logprobs_v1'


def label_token_ids(tokenizer):
    result = {}
    for token_id in sorted(set(tokenizer.get_vocab().values())):
        text = tokenizer.decode([token_id], skip_special_tokens=False)
        label = text.strip().strip("\"'").lower()
        if label in {'a','b'}:
            result[token_id] = label
    if set(result.values()) != {'a','b'}:
        raise ValueError('Tokenizer must expose both A and B labels')
    return result


def probability(top, labels):
    values = {}
    for entry in top or []:
        token = entry.get('token') if isinstance(entry,dict) else entry.token
        lp = entry.get('logprob') if isinstance(entry,dict) else entry.logprob
        if not isinstance(token,str) or not token.startswith('token_id:'):
            raise ValueError('Explicit readout requires token-ID logprob responses')
        token_id = int(token.split(':',1)[1])
        if token_id not in labels:
            continue # vLLM additionally returns the sampled token.
        if token_id in values or lp is None or not math.isfinite(lp):
            raise ValueError('Duplicate/nonfinite explicit label log probability')
        values[token_id] = lp
    if set(values) != set(labels):
        raise ValueError('Missing requested A/B token log probabilities')
    maximum = max(values.values())
    a = sum(math.exp(lp-maximum) for i,lp in values.items() if labels[i]=='a')
    b = sum(math.exp(lp-maximum) for i,lp in values.items() if labels[i]=='b')
    return a/(a+b), math.exp(maximum)*(a+b)
