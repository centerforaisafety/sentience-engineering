# Shared Model & Engine Utilities

Common helpers imported across evaluations and training:

- `model_utils.py`: Resolves base models from `configs/local_models.yaml` and dynamic `--lora-path` overlays.
- `inference.py` & `vllm_server.py`: In-process and HTTP-served vLLM engine lifecycle, constrained rating/choice logprob scoring, and hosted API dispatch.
- `lora.py` & `inkling_lora.py`: PEFT/vLLM LoRA adapter loading, parameter-mapping checks, and behavioral activation probes verifying that adapters alter logits.
- `chat_template.py`, `inkling_text.py`, & `reasoning_text.py`: Thinking-off chat template rendering and reasoning-block stripping.
- `hf_layers.py` & `gpu.py`: Architecture-aware decoder layer discovery, HyperConnection stream handling, and tensor-parallel GPU sizing.
- `results_paths.py` & `run_layout.py`: Environment loading (`.env`), output path resolution, and timestamped run metadata.
