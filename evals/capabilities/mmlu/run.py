#!/usr/bin/env python3
"""Zero-shot MMLU evaluation via exact choice logprobs."""

import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / "shared")]

from evals.capabilities.mmlu import protocol as inspect_protocol


def main() -> None:
    from evals.capabilities.mmlu.choice_logprobs import cli
    cli()


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        import traceback
        traceback.print_exc()
        if "--save_dir" in sys.argv:
            from evals.capabilities.common import save
            target = Path(sys.argv[sys.argv.index("--save_dir") + 1])
            protocol = (
                sys.argv[sys.argv.index("--protocol") + 1]
                if "--protocol" in sys.argv
                else inspect_protocol.VERSION
            )
            save(target / protocol / "status.json", {"status": "failed", "error": repr(exc)})
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
