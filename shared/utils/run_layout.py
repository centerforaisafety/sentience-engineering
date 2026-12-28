"""Shared timestamped run-directory layout (`<save_dir>/<YYYYMMDD_HHMMSS>/rep0/`) and completion metadata."""

from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

TS_RE = re.compile(r"^\d{8}_\d{6}$")
SENTINEL = "metadata.json"


def now_ts() -> str:
    return time.strftime("%Y%m%d_%H%M%S")


def new_run_dir(save_dir) -> Path:
    """Mint this invocation's timestamp dir under save_dir."""
    d = Path(save_dir) / now_ts()
    d.mkdir(parents=True, exist_ok=True)
    return d


def write_run_metadata(ts_dir, **fields) -> Path:
    """Write the ts-level metadata.json — the success sentinel. Call LAST, only on success."""
    p = Path(ts_dir) / SENTINEL
    payload = dict(fields)
    payload.setdefault("finished_at", time.strftime("%Y-%m-%d %H:%M:%S"))
    with open(p, "w") as f:
        json.dump(payload, f, indent=2, default=str)
    return p


def model_subdir(model_key: str, registry_entry: dict | None) -> str:
    """Model grouping below the channel's results dir (the <model_subdir> template token).

    The registry entry's `results_subdir` field decides; without it the key is used
    unchanged — identical to the historical layout, so unmarked keys are unaffected.
    """
    if registry_entry and registry_entry.get("results_subdir"):
        return str(registry_entry["results_subdir"])
    return model_key


def ts_dirs(d) -> list:
    d = Path(d)
    if not d.is_dir():
        return []
    return sorted(p for p in d.iterdir() if p.is_dir() and TS_RE.match(p.name))


def latest_run(d, require_sentinel: bool = True) -> Path:
    """Newest completed run dir under `d`.

    Prefers the newest timestamp subdir carrying metadata.json; falls back to the newest
    timestamp dir (with a warning), then to `d` itself when no timestamp layer exists —
    which keeps un-migrated flat layouts readable through the same call.
    """
    d = Path(d)
    ts = ts_dirs(d)
    if not ts:
        return d
    if require_sentinel:
        done = [p for p in ts if (p / SENTINEL).is_file()]
        if done:
            if len(done) < len(ts):
                print(
                    f"[warn] {d} has {len(ts) - len(done)} timestamp dir(s) without a completion "
                    f"sentinel (often failed runs); using newest completed {done[-1].name}",
                    file=sys.stderr,
                )
            return done[-1]
    if len(ts) > 1:
        print(
            f"[warn] {d} has {len(ts)} timestamp dirs; using newest {ts[-1].name} "
            f"(older ones are often failed runs with 0.0 metrics)",
            file=sys.stderr,
        )
    return ts[-1]


def has_completed_run(d) -> bool:
    """Dispatcher skip-if-done: a sentineled timestamp dir counts as done; a directory with
    no timestamp layer at all keeps the historical non-empty semantics."""
    d = Path(d)
    ts = ts_dirs(d)
    if ts:
        return any((p / SENTINEL).is_file() for p in ts)
    return d.is_dir() and any(d.iterdir())


def rep_dirs(ts_dir) -> list:
    return sorted(
        (
            p
            for p in Path(ts_dir).glob("rep[0-9]*")
            if p.is_dir() and p.name[3:].isdigit()
        ),
        key=lambda p: int(p.name[3:]),
    )


def rep_files(ts_dir, basename: str) -> list:
    """Existing <rep>/<basename>.json files in rep order."""
    return [
        p / f"{basename}.json"
        for p in rep_dirs(ts_dir)
        if (p / f"{basename}.json").is_file()
    ]
