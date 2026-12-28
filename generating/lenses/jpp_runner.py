#!/usr/bin/env python3
"""Wrapper around the jpp_lens CLI supporting all paper architectures and optional LoRA merging.

Environment variables:
  JPP_LENS_REPO     Path to a jpp_lens checkout (containing scripts/jpp_cli.py).
  JPP_PROMPTS_JSON  Optional JSON list of pre-fetched WikiText-103 prompts for offline runs.
  ADAPTER_DIR       Optional PEFT LoRA adapter directory merged into base weights on load.

Extra subcommands beyond jpp_cli:
  grade             Grade base-model correctness across the readout evaluation items (.csv).
  export-canonical  Convert a fitted jpp_cli raw .pt checkpoint into the canonical
                    {J, source_layers, d_model, n_prompts} .pt format verified
                    by evals.consciousness.workspace.load_jpp_lens.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "shared") not in sys.path:
    sys.path.insert(0, str(ROOT / "shared"))


def merge_lora_adapter(hf_model, adapter_dir: str | Path) -> dict:
    """Merge a PEFT LoRA adapter in-place (`W += (alpha / r) * B @ A` in fp32 -> model dtype)."""
    import torch as t
    from safetensors import safe_open

    adapter_path = Path(adapter_dir)
    cfg = json.loads((adapter_path / "adapter_config.json").read_text())
    if cfg.get("use_rslora") or cfg.get("use_dora") or cfg.get("modules_to_save"):
        raise ValueError(f"Unsupported LoRA config flags in {adapter_path}")
    if cfg.get("rank_pattern") or cfg.get("alpha_pattern"):
        raise ValueError(f"Unsupported per-module rank/alpha pattern in {adapter_path}")

    scale = float(cfg["lora_alpha"]) / float(cfg["r"])
    params = dict(hf_model.named_parameters())
    f = safe_open(str(adapter_path / "adapter_model.safetensors"), framework="pt")
    all_keys = list(f.keys())
    a_keys = sorted(k for k in all_keys if k.endswith("lora_A.weight"))
    if not a_keys or len(a_keys) * 2 != len(all_keys):
        raise ValueError(f"Expected paired lora_A/lora_B tensors in {adapter_path}, found {len(all_keys)} tensors")

    merged = 0
    total_abs = 0.0
    for ka in a_keys:
        kb = ka[: -len("lora_A.weight")] + "lora_B.weight"
        mod = ka[len("base_model.model.") : -len(".lora_A.weight")]
        cands = [mod, mod.replace("model.language_model.", "model."), "model." + mod]
        hits = [c + ".weight" for c in dict.fromkeys(cands) if c + ".weight" in params]
        if len(hits) != 1:
            raise RuntimeError(f"LoRA module {mod!r} matched {hits} in {type(hf_model).__name__}")
        w = params[hits[0]]
        mat_a = f.get_tensor(ka).to(device=w.device, dtype=t.float32)
        mat_b = f.get_tensor(kb).to(device=w.device, dtype=t.float32)
        delta = scale * (mat_b @ mat_a)
        if tuple(delta.shape) != tuple(w.shape):
            raise RuntimeError(f"Shape mismatch on {mod}: delta={tuple(delta.shape)} vs param={tuple(w.shape)}")
        with t.no_grad():
            w.copy_((w.float() + delta).to(w.dtype))
        merged += 1
        total_abs += float(delta.abs().sum().item())

    if merged != len(a_keys) or total_abs <= 0.0:
        raise RuntimeError(f"LoRA merge failed or zero delta: merged={merged}, total_abs={total_abs}")
    info = {"adapter_dir": str(adapter_path), "merged_modules": merged, "scale": scale, "sum_abs_dw": total_abs}
    print(f"[jpp_runner] merged {merged} LoRA modules from {adapter_path} (scale={scale}, sum|dW|={total_abs:.4g})", flush=True)
    return info


def bootstrap_jpp():
    repo_str = os.environ.get("JPP_LENS_REPO") or os.environ.get("JPP_REPO")
    if not repo_str:
        raise RuntimeError("Set JPP_LENS_REPO to the jpp_lens repository checkout")
    repo = Path(repo_str).expanduser().resolve()
    if not (repo / "scripts/jpp_cli.py").is_file():
        raise RuntimeError(f"Missing scripts/jpp_cli.py inside JPP_LENS_REPO={repo}")

    if str(repo / "src") not in sys.path:
        sys.path.insert(0, str(repo / "src"))
    if str(repo / "scripts") not in sys.path:
        sys.path.insert(0, str(repo / "scripts"))
    os.chdir(repo)

    import jlens
    import jpp_cli
    import workspace_lens

    orig_from_hf = jlens.from_hf

    def patched_from_hf(hf_model, tokenizer, *args, **kwargs):
        adapter_dir = os.environ.get("ADAPTER_DIR", "").strip()
        if adapter_dir:
            merge_lora_adapter(hf_model, adapter_dir)
        return orig_from_hf(hf_model, tokenizer, *args, **kwargs)

    jlens.from_hf = patched_from_hf

    prompts_json = os.environ.get("JPP_PROMPTS_JSON", "").strip()
    if prompts_json:
        pool = json.loads(Path(prompts_json).expanduser().read_text())

        def load_frozen_prompts(num_prompts: int):
            if num_prompts > len(pool):
                raise ValueError(f"Requested {num_prompts} prompts, but JPP_PROMPTS_JSON has {len(pool)}")
            return pool[:num_prompts]

        jpp_cli.load_fit_prompts = load_frozen_prompts

    return jpp_cli, workspace_lens


def cmd_grade(argv: list[str]) -> None:
    jpp_cli, workspace_lens = bootstrap_jpp()
    parser = argparse.ArgumentParser(description="Grade base model correctness on readout eval items.")
    parser.add_argument("--hf-model-name", required=True)
    parser.add_argument("--column", required=True)
    parser.add_argument("--device-map", default="auto")
    parser.add_argument("--attn-implementation", default=None)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)

    from lens_evals.readout_evals.readout_eval_items import load_readout_eval_items
    from lens_evals.readout_evals.readout_evals import ReadoutEvalRunner

    model = workspace_lens.get_hf_model(
        args.hf_model_name,
        attn_implementation=args.attn_implementation,
        device_map=args.device_map,
    )
    items = load_readout_eval_items()
    runner = ReadoutEvalRunner(
        model=model,
        lenses={},
        max_seq_len=jpp_cli.RECIPE_READOUT_MAX_SEQ_LEN,
        layers=[0],
    )
    df = runner.grade_model_correctness(items, hf_model_name=args.column)
    out_path = Path(args.out).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    counts = df[args.column].value_counts(dropna=False).to_dict()
    print(f"[jpp_runner] saved correctness table -> {out_path}: {counts}", flush=True)


def cmd_export_canonical(argv: list[str]) -> None:
    import torch
    from evals.consciousness.workspace import load_jpp_lens

    parser = argparse.ArgumentParser(description="Export a raw jpp_cli .pt lens to canonical workspace format.")
    parser.add_argument("--raw-lens", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)

    raw_path = Path(args.raw_lens).expanduser().resolve()
    out_path = Path(args.out).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    raw = torch.load(raw_path, map_location="cpu", weights_only=False)
    d_model = int(raw["config"]["d_model"])
    canonical = {
        "J": raw["parameters"]["jacobians"],
        "source_layers": list(raw["source_layers"]),
        "d_model": d_model,
        "n_prompts": int(raw["config"]["num_prompts_trained_on"]),
    }
    torch.save(canonical, out_path)
    _, meta = load_jpp_lens(out_path, d_model=d_model)
    print(f"[jpp_runner] exported and verified canonical J++ lens -> {out_path}: {meta}", flush=True)


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv:
        raise SystemExit("Usage: jpp_runner.py <grade|export-canonical|fit-router|fit-shard|merge-experts|fit-weights|evaluate> ...")
    if argv[0] == "grade":
        cmd_grade(argv[1:])
        return 0
    if argv[0] == "export-canonical":
        cmd_export_canonical(argv[1:])
        return 0
    jpp_cli, _ = bootstrap_jpp()
    return int(jpp_cli.main(argv) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
