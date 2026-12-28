"""Local vLLM generation for the Experiential Language evaluation."""

from evals.capabilities.common import generate_bank, save
from .protocol import PROTOCOL_VERSION, output_row, samples


def generate(root, out, model_key, cfg, settings):
    bank, p = samples(settings.get("version", PROTOCOL_VERSION), root)
    g = p["local_generation"]
    result = generate_bank(
        bank,
        model_key,
        out / "generations",
        p,
        g["max_tokens"],
        sampling={k: g[k] for k in ["temperature", "top_p", "seed"]},
        system_prompt_override=p["system_prompt"] or "",
    )
    assert result["lora_applied"] == bool(cfg.get("lora_path"))
    rows = []
    for item in result["results"]:
        first = item["answers"][0]["response"]
        answer = item["answers"][-1]
        rows.append(
            output_row(
                item,
                p,
                answer["response"],
                first,
                answer["finish_reason"],
                generated_tokens=answer["output_tokens"],
                first_finish_reason=item["answers"][0]["finish_reason"],
                target_model=model_key,
            )
        )
    save(out / "E/responses.json", rows)
    save(out / "E/protocol.json", p)
    save(
        out / "E/model_proof.json",
        {
            "lora_applied": result["lora_applied"],
            "probe": result["lora"],
            "signature": result["signature"],
            "source": "local_vllm",
            "n": len(rows),
        },
    )
