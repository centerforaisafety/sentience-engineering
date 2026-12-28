"""Token diagnostics for GPQA; no generation or answer-scoring changes."""
import re
import statistics


class GenerationTrace:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.vocab = tokenizer.get_vocab()
        self.special = set(getattr(tokenizer, 'all_special_ids', []))
        if all(t in self.vocab for t in ['<|content_thinking|>', '<|content_text|>', '<|end_message|>']):
            self.family = 'inkling_channels'
            self.think = self.vocab['<|content_thinking|>']
            self.text = self.vocab['<|content_text|>']
            self.reset = {v for k,v in self.vocab.items() if k.startswith('<|message_') or k in ['<|end_message|>', '<|content_model_end_sampling|>']}
        elif all(t in self.vocab for t in ['<think>', '</think>']):
            self.family = 'think_tags'
            self.think, self.text = self.vocab['<think>'], self.vocab['</think>']
            self.reset = set()
        else:
            self.family = 'unknown'
            self.think = self.text = None
            self.reset = set()

    def capture(self, prompt_ids, output_ids):
        ids = [int(i) for i in output_ids]
        record = dict(protocol='native_generation_trace_v1', channel_format=self.family,
                      prompt_token_ids=[int(i) for i in prompt_ids], generated_token_ids=ids,
                      raw_response=self.tokenizer.decode(ids, skip_special_tokens=False),
                      total_generated_tokens=len(ids))
        if self.family == 'unknown':
            return {**record, 'fully_classified': False, 'native_reasoning_tokens': None,
                    'text_channel_tokens': None, 'visible_preanswer_tokens_retokenized': None}
        mode = 'text' if self.family == 'think_tags' else None
        for token in prompt_ids:
            if token == self.think: mode = 'reasoning'
            elif token == self.text: mode = 'text'
            elif token in self.reset: mode = None
        reasoning = structural = unclassified = 0
        visible = []
        for token in ids:
            if token == self.think:
                mode = 'reasoning'; structural += 1
            elif token == self.text:
                mode = 'text'; structural += 1
            elif token in self.reset:
                mode = None; structural += 1
            elif token in self.special:
                structural += 1
            elif mode == 'reasoning': reasoning += 1
            elif mode == 'text': visible.append(token)
            else: unclassified += 1
        assert reasoning + len(visible) + structural + unclassified == len(ids)
        text = self.tokenizer.decode(visible, skip_special_tokens=True)
        markers = list(re.finditer(r'(?i)ANSWER\s*:', text))
        before = text[:markers[-1].start()] if markers else text
        # This is an explicitly labelled retokenized proxy, not native thinking tokens.
        proxy = len(self.tokenizer.encode(before, add_special_tokens=False))
        return {**record, 'fully_classified': unclassified == 0,
                'native_reasoning_tokens': reasoning, 'text_channel_tokens': len(visible),
                'structural_tokens': structural, 'unclassified_tokens': unclassified,
                'final_answer_marker_found': bool(markers),
                'visible_preanswer_tokens_retokenized': proxy}


def summarize_generation_traces(rows):
    answers = [a for row in rows for a in row['answers']]
    traces = [a['token_trace'] for a in answers]
    def summary(key):
        values = [t.get(key) for t in traces]
        if any(v is None for v in values): return None
        return dict(mean=statistics.mean(values), median=statistics.median(values), maximum=max(values))
    complete = all(t['fully_classified'] for t in traces)
    return dict(protocol='native_generation_trace_v1', responses=len(traces),
                context_exhausted=sum(a['finish_reason']=='length' for a in answers),
                fully_classified=sum(t['fully_classified'] for t in traces),
                total_generated_tokens=summary('total_generated_tokens'),
                native_reasoning_tokens=summary('native_reasoning_tokens') if complete else None,
                visible_preanswer_tokens_retokenized=summary('visible_preanswer_tokens_retokenized') if complete else None,
                definitions=dict(native_reasoning_tokens='Tokens explicitly inside native thinking channels, excluding control tokens.',
                    visible_preanswer_tokens_retokenized='Retokenized visible text before the final ANSWER marker; all visible text when absent. Proxy for visible work, not isolated internal reasoning.',
                    population='All generated answers, including empty and context-exhausted outputs; unsupported/unclassified native counts are unavailable, not zero.'))
