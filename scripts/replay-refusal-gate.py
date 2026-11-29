#!/usr/bin/env python3
"""Replay the refusal gate over finished answer files. No model calls.

    .venv/bin/python scripts/replay-refusal-gate.py data/results/r2/answers_*.jsonl

Why this exists. The gate in `Agent.gate` turns `answered` into
`not_in_corpus` when an answer's own first clause says the value could not be
established. Unlike a change to the composer's prompt, it is a pure function
of text that has already been written, so its blast radius can be measured
over runs that already exist -- on 29 Nov that was two complete runs, 200
answer samples, for nothing. A prompt change can only be measured by spending
quota, and the figure it produces is entangled with every other answer the
new prompt moved.

That asymmetry is the whole argument for preferring a post-filter when one
will do, and this script is how the claim is checked rather than asserted.
Run it over any answers file -- including the submitted ones -- and it names
every record the gate would change.

Exit status is 0 always: this reports, it does not gate.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.r2.agent import _opens_with_refusal      # noqa: E402
from src.r2.audit import _REFUSAL                 # noqa: E402


def main(paths: list[str]) -> int:
    if not paths:
        print(__doc__)
        return 0
    print(f"{len(_REFUSAL)} refusal phrases, shared with audit.py\n")
    for path in paths:
        rows = [json.loads(line) for line in
                open(path, encoding="utf-8") if line.strip()]
        fires, inert = [], []
        for r in rows:
            if not _opens_with_refusal(r.get("answer", "")):
                continue
            (fires if r.get("status") == "answered" else inert).append(r)
        name = Path(path).name
        print(f"{name}  ({len(rows)} answers)")
        print(f"  the gate changes {len(fires)} record(s)"
              + (":" if fires else ""))
        for r in fires:
            lead = " ".join(r["answer"].split())[:90]
            print(f"    {r['qid']}  answered -> not_in_corpus   {lead!r}")
        if inert:
            print(f"  {len(inert)} further record(s) read as a refusal but are "
                  f"already not `answered`, so the gate leaves them alone: "
                  f"{', '.join(r['qid'] for r in inert)}")
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
