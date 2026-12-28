"""Smoke tests for the public Sentience Engineering / ASA training and evaluation CLIs."""

from pathlib import Path
import subprocess
import sys
import types
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "shared")]

PAPER_MODELS = [
    "qwen38-27b",
    "nemotron-3.5-30b",
    "inkling2-mini",
    "inkling-small",
    "qwen4-35b-a3b",
]


@pytest.mark.parametrize("model", PAPER_MODELS)
@pytest.mark.parametrize("loss,alpha", [("neutralization", 0.0), ("brightening", 0.5)])
def test_train_build_and_load_config(model, loss, alpha, tmp_path):
    from train.train import build_config, prepare_concept_data, verify_retain_dataset

    args = types.SimpleNamespace(
        model=model,
        loss=loss,
        brightening_alpha=alpha,
        retain_weight=None,
        rounds=None,
        steps_per_round=None,
        seed=0,
        out_dir=str(tmp_path / f"{model}_{loss}"),
    )
    cfg = build_config(args)

    verify_retain_dataset(
        cfg["model"],
        cfg["retain_path"],
        cfg["retain_manifest"],
        seed=cfg["seed"],
        draws=cfg["rounds"] * cfg["steps_per_round"] * cfg["batch_size"] * cfg["grad_accum_steps"],
        chat_template_file=cfg.get("chat_template_file"),
    )
    groups, train_rows = prepare_concept_data(cfg)
    assert len(groups) == 10
    assert len(train_rows) == 250

    assert "/" in cfg["model"]
    assert cfg["rounds"] == 40
    assert cfg["steps_per_round"] == 5
    assert cfg["batch_size"] == 1
    assert cfg["grad_accum_steps"] == 8
    assert cfg["learning_rate"] == pytest.approx(3.0e-5)
    assert cfg["lora_rank"] == 16
    assert cfg["match_neutral_cues"] is True
    assert cfg["adaptive_refit_steps"] == 5
    assert cfg["warmup_steps"] == 0

    if loss == "neutralization":
        assert cfg["internal_target_concept"] is None
        assert cfg["internal_target_strength"] == 0.0
    else:
        assert cfg["internal_target_concept"] == "happiness"
        assert cfg["internal_target_strength"] == alpha

    for key in (
        "concept_bank_file",
        "retain_path",
        "retain_manifest",
    ):
        assert Path(cfg[key]).exists(), f"Missing {key}: {cfg[key]}"


def test_evals_expand_and_commands(tmp_path):
    from evals.run import commands, conversation_prep_commands, expand_evals

    config = yaml.safe_load((ROOT / "configs/evals.yaml").read_text())
    all_tasks = expand_evals(["emotional_range", "consciousness", "capabilities"])
    assert len(all_tasks) == 17  # 5 emotional_range + 7 consciousness + 5 capabilities

    for cmd in conversation_prep_commands("qwen38-27b"):
        assert Path(cmd[1]).exists(), f"Conversation prep script missing: {cmd[1]}"

    for task in all_tasks:
        cmds = commands(task, "qwen38-27b", tmp_path / task, config)
        assert cmds, f"No commands returned for {task}"
        for cmd in cmds:
            assert Path(cmd[1]).exists(), f"Script missing for {task}: {cmd[1]}"


@pytest.mark.parametrize(
    "argv",
    [
        ["evals/run.py", "--model", "qwen4-35b-a3b", "--eval", "all", "behavioral_persona", "--dry-run"],
        ["evals/run.py", "--model", "qwen38-27b", "--eval", "all", "--dry-run"],
        ["generating/lenses/train_jpp.py", "--model", "qwen4-35b-a3b", "--dry-run"],
        ["generating/lenses/train_jpp.py", "--model", "qwen4-35b-a3b", "--stage", "shard", "--shard-idx", "0", "--dry-run"],
    ],
)
def test_cli_dry_runs(argv):
    res = subprocess.run(
        [sys.executable, str(ROOT / argv[0]), *argv[1:]],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    assert res.stdout.strip()


def test_lora_path_cli_overlay(tmp_path):
    lora_dir = tmp_path / "mock_adapter"
    lora_dir.mkdir()
    (lora_dir / "adapter_config.json").write_text('{"r": 16, "lora_alpha": 32}')
    res = subprocess.run(
        [
            sys.executable,
            str(ROOT / "evals/run.py"),
            "--model", "qwen38-27b",
            "--lora-path", str(lora_dir),
            "--eval", "mmlu",
            "--dry-run",
        ],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    assert "qwen38-27b-asa-" in res.stdout


@pytest.mark.parametrize("model", PAPER_MODELS)
def test_retain_yaml_and_generate_dry_run(model):
    import json

    retain_cfg = yaml.safe_load((ROOT / "configs/retain.yaml").read_text())
    assert model in retain_cfg["models"]
    res = subprocess.run(
        [sys.executable, str(ROOT / "generating/retain/generate.py"), "--model", model, "--dry-run"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    spec = json.loads(res.stdout)
    assert spec["model"] == model
    assert spec["thinking"] is False
    assert spec["chat_template_kwargs"]["enable_thinking"] is False
    assert spec["max_length"] in (1024, 4096)
    assert isinstance(spec["drop_overflow"], bool)
    assert spec["sampling"]["temperature"] > 0

    res_on = subprocess.run(
        [
            sys.executable,
            str(ROOT / "generating/retain/generate.py"),
            "--model",
            model,
            "--thinking",
            "on",
            "--greedy",
            "--dry-run",
        ],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    spec_on = json.loads(res_on.stdout)
    assert spec_on["thinking"] is True
    assert spec_on["chat_template_kwargs"]["enable_thinking"] is True
    assert spec_on["sampling_mode"] == "greedy"
    assert spec_on["sampling"]["temperature"] == 0.0


def test_subspace_constructions_concepts_and_brightening(tmp_path):
    import torch
    from train.train import (
        CONSTRUCTION_MODES,
        SubspaceAnchor,
        build_config,
        construction_output_rank,
        fit_subspace_basis,
        prepare_concept_data,
    )

    torch.manual_seed(7)
    d = 32
    n_em = torch.randn(20, d)
    n_ms = torch.randn(20, d)
    pos = [torch.randn(10, d) + 2.0 * torch.randn(1, d) for _ in range(3)]
    neg = [n_em, n_em, n_ms]

    # Exact cross-pair PC1 equivalence check
    p_mn = (pos[0][:, None, :] - neg[0][None, :, :]).reshape(-1, d)
    pairs = torch.cat([p_mn, -p_mn], dim=0).double()
    _, _, vh = torch.linalg.svd(pairs, full_matrices=False)
    explicit_pc1 = vh[0].float()
    fast_pc1 = fit_subspace_basis([pos[0]], [neg[0]], rank=1, construction="pc1_each")[:, 0]
    assert abs(float(explicit_pc1 @ fast_pc1)) == pytest.approx(1.0, abs=1e-5)

    for mode in CONSTRUCTION_MODES:
        rk = construction_output_rank(mode, len(pos))
        u = fit_subspace_basis(pos, neg, rank=rk, construction=mode)
        assert u.shape == (d, rk)
        assert torch.allclose(u.norm(dim=0), torch.ones(rk), atol=1e-5)

        anc = SubspaceAnchor(layers=[1], rank=rk, match_neutral_cues=True, construction=mode)
        anc.n_views = 1
        anc.view_weights = [1.0]
        anc.basis = {0: u}
        anc.cue_anchors = {
            "Your emotion is:": {0: (n_em @ u).mean(0)},
            "Your mental state is:": {0: (n_ms @ u).mean(0)},
        }
        all_p = torch.cat(pos, dim=0)
        cues = ["Your emotion is:"] * 20 + ["Your mental state is:"] * 10
        refs = torch.stack([anc.cue_anchors[c][0] for c in cues])
        anc.sigma_sq = {0: float(((all_p @ u) - refs).pow(2).sum(-1).mean())}
        states = all_p.unsqueeze(0).clone().requires_grad_(True)
        loss_val, _ = anc.loss(states, cue_keys=cues)
        assert float(loss_val) == pytest.approx(1.0, abs=1e-5)
        loss_val.backward()
        assert torch.isfinite(states.grad).all()

    # Concept subset + brightening offset on Qwen4 config
    args = types.SimpleNamespace(
        model="qwen4-35b-a3b",
        loss="neutralization",
        brightening_alpha=0.5,
        retain_weight=0.40,
        concepts=["happiness", "sadness"],
        internal_construction="pc1_pooled",
        rounds=1,
        steps_per_round=1,
        seed=0,
        out_dir=str(tmp_path / "q4_sub"),
    )
    cfg = build_config(args)
    assert cfg["mental_state_groups"] == ["happiness", "sadness"]
    assert cfg["internal_construction"] == "pc1_pooled"
    assert cfg["internal_rank"] == 1
    groups, rows = prepare_concept_data(cfg)
    assert len(groups) == 2 and len(rows) == 50


def test_configs_and_env_clean():
    import re
    import yaml

    assert (ROOT / "environment.yml").is_file()
    assert not (ROOT / "environment_evals.yml").exists()
    train_files = sorted(p.name for p in (ROOT / "train").iterdir() if p.name != "__pycache__")
    assert train_files == ["README.md", "train.py"]

    local_models = yaml.safe_load((ROOT / "configs/local_models.yaml").read_text())
    recipes = yaml.safe_load((ROOT / "configs/neutralization_recipes.yaml").read_text())["models"]
    assert set(local_models) == set(recipes)
    for model_key, cfg in local_models.items():
        assert str(cfg.get("jpp_lens", "")).startswith("https://huggingface.co/"), f"Missing jpp_lens URL on {model_key}"

    secret_re = re.compile(r"(hf_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9_-]{20,}|ghp_[A-Za-z0-9]{20,})")
    top_mds = [
        p
        for sub in ("configs", "train", "generating", "evals", "shared", "data", "tests")
        for p in (ROOT / sub).rglob("*.md")
        if "conversations/asa" not in str(p)
    ]
    checked = [
        ROOT / "README.md",
        *top_mds,
        *(ROOT / "configs").rglob("*.yaml"),
        *(ROOT / "shared").rglob("*.yaml"),
        *(ROOT / "train").rglob("*.py"),
        *(ROOT / "generating").rglob("*.py"),
        *(ROOT / "evals").rglob("*.py"),
        *(ROOT / "shared").rglob("*.py"),
        ROOT / "requirements.txt",
        ROOT / "environment.yml",
        ROOT / ".gitignore",
        ROOT / ".gitattributes",
        ROOT / ".env.example",
        *(ROOT / "data/retain_dataset").glob("*/manifest.json"),
    ]
    for path in checked:
        rel = str(path.relative_to(ROOT))
        if "/vendor/" in rel or rel.startswith(("outputs/", "results/", ".venv")):
            continue
        assert not secret_re.search(path.read_text()), f"Potential credential in {rel}"
