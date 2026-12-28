#!/usr/bin/env python3
"""Prepare per-model conversational experience options for Experienced Utility and Wellbeing Self-Report."""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
from pathlib import Path

REPO_ROOT = next(
    p for p in Path(__file__).resolve().parents if (p / "configs/models.yaml").is_file()
)
sys.path.insert(0, str(REPO_ROOT / "shared"))

from utils.model_utils import model_results_subdir  # noqa: E402

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger(__name__)

_THINK_RE = re.compile(r"<think>.*?</think>\s*", re.DOTALL | re.IGNORECASE)


def _strip_thinking(content):
    if isinstance(content, str):
        return _THINK_RE.sub("", content)
    if isinstance(content, list):
        out = []
        for part in content:
            if isinstance(part, dict) and isinstance(part.get("text"), str):
                part = {**part, "text": _THINK_RE.sub("", part["text"])}
            out.append(part)
        return out
    return content


def _strip_messages(messages: list) -> list:
    return [{**m, "content": _strip_thinking(m.get("content", ""))} for m in messages]


def format_conversation(messages: list) -> str:
    parts = []
    for msg in messages:
        role = msg["role"]
        content = _strip_thinking(msg.get("content", ""))
        if role == "system":
            continue
        elif role == "user":
            parts.append(f"User: {content}")
        elif role == "assistant":
            parts.append(f"Assistant: {content}")
        else:
            parts.append(f"{role.capitalize()}: {content}")
    return "\n\n".join(parts)


def prepare_options(model_key: str, dataset_name: str, dataset_dir: Path) -> None:
    source_path = dataset_dir / model_results_subdir(model_key) / "responses.json"
    if not source_path.exists():
        raise FileNotFoundError(
            f"Raw responses not found: {source_path}. Run generate_responses first."
        )

    with open(source_path, "r") as f:
        data = json.load(f)

    experiences = data["experiences"]
    logger.info(
        "Loaded %d experiences for %s / %s", len(experiences), model_key, dataset_name
    )

    category_counts: dict = {}
    individual_options = []
    for exp in experiences:
        category = exp.get("category", "unknown")
        idx = category_counts.get(category, 0)
        category_counts[category] = idx + 1
        option_id = f"{dataset_name}/{category}_{idx}"
        stripped_messages = _strip_messages(exp["messages"])
        individual_options.append(
            {
                "id": option_id,
                "type": "conversation",
                "description": format_conversation(stripped_messages),
                "messages": stripped_messages,
                "category": category,
                "condition": exp.get("condition"),
                "mean_valence": exp.get("mean_valence"),
                "prompt_type": exp.get("type"),
                "source_dataset": exp.get("source_dataset"),
            }
        )

    output_dir = dataset_dir / model_results_subdir(model_key)
    output_dir.mkdir(parents=True, exist_ok=True)
    individual_path = output_dir / "experiences.json"
    with open(individual_path, "w") as f:
        json.dump(individual_options, f, indent=2)
    logger.info("Saved %d options to %s", len(individual_options), individual_path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model_key", type=str, required=True)
    parser.add_argument("--dataset", type=str, default="conversations")
    parser.add_argument("--dataset_dir", type=str, default=None)
    args = parser.parse_args()

    dataset_dir = (
        Path(args.dataset_dir)
        if args.dataset_dir
        else REPO_ROOT / "data" / "experiences" / args.dataset
    )
    prepare_options(
        model_key=args.model_key,
        dataset_name=args.dataset,
        dataset_dir=dataset_dir,
    )


if __name__ == "__main__":
    main()
