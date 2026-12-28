"""Binary YES/NO LLM judge for Concept-Injection Introspection, cached on disk by question.

Uses the shared API client in-process, or delegates to `JUDGE_PYTHON` when set.
"""
import asyncio
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[3]


def key(model, question):
    return hashlib.sha256(f"{model}\n{question}".encode()).hexdigest()


def answer(model, concurrency, cache_path, questions, label="judge"):
    """Ask the questions that are not in the cache and add the answers to it. Returns the cost so far, as text."""
    sys.path[:0] = [str(ROOT), str(ROOT / "shared")]
    from shared.judging import load_agent
    cache_path = Path(cache_path)
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    agent, loop = load_agent(model), asyncio.new_event_loop()
    for s in range(0, len(questions), 2000):
        part = questions[s:s + 2000]
        replies = loop.run_until_complete(agent.batch([[{"role": "user", "content": q}] for q in part], concurrency=concurrency, description=label))
        for q, r in zip(part, replies):
            text = (r.content or "").strip().upper()
            if not text.startswith(("YES", "NO")):
                raise ValueError(f"the judge answered neither YES nor NO: {text[:80]!r}")
            cache[key(model, q)] = text.startswith("YES")
        cache_path.write_text(json.dumps(cache))
    return agent.cost_display()


class Judge:
    def __init__(self, settings, cache_path):
        self.model, self.concurrency, self.path = settings["judge_model"], settings["judge_concurrency"], Path(cache_path)
        self.calls, self.costs = 0, []

    def ask(self, questions, label):
        """One bool per question; a question of None (an empty reply) is False without a call."""
        cache = json.loads(self.path.read_text()) if self.path.exists() else {}
        todo = sorted({q for q in questions if q is not None and key(self.model, q) not in cache})
        if todo:
            if os.environ.get("JUDGE_PYTHON"):
                qfile = self.path.with_suffix(".questions.json")
                qfile.write_text(json.dumps(todo))
                done = subprocess.run([os.environ["JUDGE_PYTHON"], __file__, self.model, str(self.concurrency), str(self.path), str(qfile)],
                                      check=True, capture_output=True, text=True)
                cost = done.stdout.strip().splitlines()[-1]
            else:
                cost = answer(self.model, self.concurrency, self.path, todo, f"judge {label}")
            self.calls += len(todo)
            self.costs.append(cost)
            print(f"[judge] {label}: {len(todo)} new questions, cost {cost}", flush=True)
            cache = json.loads(self.path.read_text())
        return [q is not None and cache[key(self.model, q)] for q in questions]


if __name__ == "__main__":
    print(answer(sys.argv[1], int(sys.argv[2]), sys.argv[3], json.loads(Path(sys.argv[4]).read_text())))
