# Mental-State Scenario Generation

Generates the 10-concept second-person scenario bank (`25` scenarios per target concept + `200` neutral scenarios) used to construct the ASA target subspace $U$.

- [`definitions.json`](definitions.json): Definitions for the 6 primary emotions, 4 attentional/mental states, and neutral routine controls.
- [`prompt.txt`](prompt.txt) & [`fewshots.json`](fewshots.json): Verbatim few-shot generation prompt from the paper.
- [`generate.py`](generate.py): Queries the configured generator model (`claude-opus-5-5` by default), validates second-person formatting and uniqueness, and writes `bank.json` via [`finalize_second_person.py`](finalize_second_person.py).

```bash
python generating/scenarios/generate.py --output data/concepts_regenerated
```
