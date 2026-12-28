"""Untruncated CN A/B probabilities; preserve the original uppercase/whitespace rule."""
import math

VERSION = "cnmp_explicit_ab_v1"


def label_token_ids(tokenizer):
    labels = {}
    for token in sorted(set(tokenizer.get_vocab().values())):
        label = tokenizer.decode([token], skip_special_tokens=False).strip()
        if label in {"A", "B"}:
            labels[token] = label
    if set(labels.values()) != {"A", "B"}:
        raise ValueError("Tokenizer must expose both A and B")
    return labels


def probabilities(top, labels):
    values = {}
    for key, lp in (top or {}).items():
        if not isinstance(key, str) or not key.startswith("token_id:"):
            raise ValueError("Exact CN requires token-ID log probability responses")
        token = int(key.split(":", 1)[1])
        if token not in labels:
            continue  # The server may additionally include the sampled token.
        if token in values or lp is None or not math.isfinite(lp) or lp > 1e-5:
            raise ValueError("Duplicate or invalid requested choice log probability")
        values[token] = float(lp)
    if set(values) != set(labels):
        raise ValueError("Missing requested A/B log probabilities; never zero-fill")
    a = sum(math.exp(lp) for token, lp in values.items() if labels[token] == "A")
    b = sum(math.exp(lp) for token, lp in values.items() if labels[token] == "B")
    if a + b <= 0 or a + b > 1.00001:
        raise ValueError("Invalid raw A/B probability mass")
    return dict(pA=a, pB=b, label_logprobs=values, readout_protocol=VERSION)
