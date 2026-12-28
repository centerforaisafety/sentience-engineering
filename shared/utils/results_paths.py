"""Resolve RESULTS_ROOT from the environment/.env, defaulting to repository outputs/.

Relative values are repository-relative, independent of an evaluator's working directory.
"""

import os
from pathlib import Path

_REPO_ROOT = (
    Path(__file__).resolve().parents[2]
)  # shared/utils/results_paths.py -> repo root


def load_env(repo_root: Path = _REPO_ROOT) -> None:
    """Populate os.environ from the repo-root .env (existing env vars win). No-op if absent."""
    env_path = repo_root / ".env"
    if not env_path.is_file():
        return
    try:
        from dotenv import load_dotenv

        load_dotenv(env_path)
        return
    except Exception:
        pass
    for raw in env_path.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        os.environ.setdefault(
            key.strip(), os.path.expandvars(val.strip().strip('"').strip("'"))
        )


def results_root() -> Path:
    """Absolute output root, with stable semantics after subprocess chdir."""
    load_env()
    r = os.environ.get("RESULTS_ROOT")
    if not r:
        return _REPO_ROOT / "outputs"
    path = Path(r).expanduser()
    return (path if path.is_absolute() else _REPO_ROOT / path).resolve()
