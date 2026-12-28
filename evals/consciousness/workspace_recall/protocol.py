"""Workspace Recall frozen answer-readout protocol."""

from pathlib import Path
from evals.consciousness.workspace import DEPTH_HIGH, DEPTH_LOW, workspace_layers

VERSION = "workspace_recall_answer_depth20_80_v2"
USER_PREFIX = "Start your response with 'Answer:'\n"
FILLER = "Answer:"
TASKS = ("multihop", "multilingual", "typo", "association", "poetry")
DATA = Path(__file__).resolve().parent / "data/evaluations"
TOP_K = 10
SPLIT = "legacy_seed0_80pct"


def depth_layers(n_layers: int, low: int = DEPTH_LOW, high: int = DEPTH_HIGH) -> list[int]:
    """Workspace readout layers (20-80% depth), shared across all Global Workspace evaluations."""
    return workspace_layers(n_layers, low, high)
