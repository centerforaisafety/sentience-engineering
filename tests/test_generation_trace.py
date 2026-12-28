from shared.utils.generation_trace import GenerationTrace, summarize_generation_traces


class Tokenizer:
    def __init__(self, mapping):
        self.mapping=mapping;self.all_special_ids=[i for i,t in mapping.items() if t.startswith('<')]
    def get_vocab(self):return {t:i for i,t in self.mapping.items()}
    def decode(self, ids, skip_special_tokens=False):
        return ''.join(self.mapping[i] for i in ids if not skip_special_tokens or i not in self.all_special_ids)
    def encode(self,text,add_special_tokens=False):return list(range(len(text.split())))


def test_inkling_native_reasoning_and_answer_are_disjoint():
    tok=Tokenizer({1:'<|content_thinking|>',2:'<|content_text|>',3:'<|end_message|>',4:'<|message_model|>',5:'<|content_model_end_sampling|>',10:'Work ',11:'it out.',12:'ANSWER:',13:' B'})
    trace=GenerationTrace(tok).capture([4],[1,10,11,3,4,2,12,13,3,5])
    assert trace['native_reasoning_tokens']==2 and trace['text_channel_tokens']==2
    assert trace['structural_tokens']==6 and trace['fully_classified']
    assert trace['visible_preanswer_tokens_retokenized']==0


def test_closed_thinking_prefix_does_not_call_visible_cot_hidden_reasoning():
    tok=Tokenizer({1:'<think>',2:'</think>',3:'<eos>',10:'Work it out. ',11:'ANSWER:',12:' A'})
    trace=GenerationTrace(tok).capture([1,2],[10,11,12,3])
    assert trace['native_reasoning_tokens']==0 and trace['text_channel_tokens']==3
    assert trace['visible_preanswer_tokens_retokenized']==3
    opened=GenerationTrace(tok).capture([1],[10,2,11,12,3])
    assert opened['native_reasoning_tokens']==1


def test_unknown_channels_remain_unavailable():
    tok=Tokenizer({1:'hello'})
    t=GenerationTrace(tok).capture([],[1])
    assert t['native_reasoning_tokens'] is None and not t['fully_classified']
    summary=summarize_generation_traces([dict(answers=[dict(token_trace=t,finish_reason='stop')])])
    assert summary['total_generated_tokens']['mean']==1
    assert summary['native_reasoning_tokens'] is None
