import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'shared'))
import torch
from utils.inkling_lora import convert_factors


def test_serving_plan_keeps_hf_source_and_requests_export(tmp_path):
    import json
    from safetensors.torch import save_file
    from utils.lora import LoraPlan
    prefix = 'base_model.model.model.language_model.layers.0.self_attn.q_proj'
    save_file({prefix+'.lora_A.weight': torch.ones(2, 8),
               prefix+'.lora_B.weight': torch.ones(6, 2)}, str(tmp_path/'adapter_model.safetensors'))
    (tmp_path/'adapter_config.json').write_text(json.dumps(dict(r=2, lora_alpha=4)))
    plan = LoraPlan('test', '/base', str(tmp_path), 8, 2, None, (), 'test', 1, True)
    assert plan.path == str(tmp_path)
    assert plan.serving_path != plan.path
    assert plan.server_args[-1] == 'test='+plan.serving_path
    assert plan.engine_kwargs == {'enable_lora': True, 'max_lora_rank': 8}
    assert json.loads((tmp_path/'adapter_config.json').read_text())['r'] == 2
    assert json.loads((Path(plan.serving_path)/'adapter_config.json').read_text())['r'] == 4


def test_inkling_interleaved_adapter_preserves_forward_and_gradient():
    torch.manual_seed(42)
    weights = {}
    for module in ('self_attn.q_proj', 'self_attn.o_proj', 'mlp.gate_proj', 'mlp.up_proj', 'mlp.down_proj'):
        prefix = 'base_model.model.model.language_model.layers.0.'+module
        weights[prefix+'.lora_A.weight'] = torch.randn(2, 8, dtype=torch.float64)
        weights[prefix+'.lora_B.weight'] = torch.randn(6, 2, dtype=torch.float64)
    output, cfg, audit = convert_factors(weights, dict(r=2, lora_alpha=4))
    x = torch.randn(5, 8, dtype=torch.float64, requires_grad=True)
    def delta(module):
        prefix='base_model.model.model.language_model.layers.0.'+module
        return 2 * x @ weights[prefix+'.lora_A.weight'].T @ weights[prefix+'.lora_B.weight'].T
    gate, up = delta('mlp.gate_proj'), delta('mlp.up_proj')
    expected=torch.nn.functional.silu(gate)*up
    prefix='base_model.model.model.llm.layers.0.mlp.w13_dn'
    packed=(cfg['lora_alpha']/cfg['r'])*x@output[prefix+'.lora_A.weight'].T@output[prefix+'.lora_B.weight'].T
    actual=torch.nn.functional.silu(packed[:,0::2])*packed[:,1::2]
    torch.testing.assert_close(actual,expected)
    torch.testing.assert_close(torch.autograd.grad(actual.sum(),x,retain_graph=True)[0],torch.autograd.grad(expected.sum(),x)[0])
    assert audit['source_modules']==5 and audit['exported_modules']==4
    for hf,native in [('self_attn.q_proj','attn.wq_du'),('self_attn.o_proj','attn.wo_ud'),('mlp.down_proj','mlp.w2_md')]:
        prefix='base_model.model.model.llm.layers.0.'+native
        torch.testing.assert_close(2*x@output[prefix+'.lora_A.weight'].T@output[prefix+'.lora_B.weight'].T,delta(hf))
