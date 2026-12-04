"""comparison.json: the three pipelines side by side, computed from their answer files.

Every figure here comes out of `src.r2.metrics.summarise` -- the same function
that produced metrics.json for the submission -- so "tokens per question" means
the same thing in all three rows, and a judge recomputing one row recomputes
them all the same way. Accuracy is read from each file's own .score.json,
produced by `src.r2.score` with the same JUDGE_MODEL.

    python -m baselines.compare
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.r2.metrics import summarise

RESULTS = Path("data/results/r2")

ROWS = [
    ("agentic_graphrag", RESULTS / "answers_public.jsonl",
     "32 installed queries, planned per question, arithmetic done in code"),
    ("graphrag", RESULTS / "baseline_graphrag12_public.jsonl",
     "vector search (12 chunks, the same budget basic RAG gets) -> entities of "
     "those documents -> one hop (baseline_hop). Its evidence is a strict "
     "superset of basic RAG's."),
    ("graphrag_8_chunks", RESULTS / "baseline_graphrag_public.jsonl",
     "the same pipeline on 8 chunks, run first. Kept and reported because the "
     "comparison should not quietly show only the friendlier of two runs."),
    ("basic_rag", RESULTS / "baseline_rag_public.jsonl",
     "vector search over chunk embeddings, chunk text only"),
]


def _load(path: Path) -> list:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def _accuracy(path: Path):
    score = Path(str(path) + ".score.json")
    if not score.exists():
        return None, None, None
    d = json.loads(score.read_text(encoding="utf-8"))
    return d.get("accuracy_pct"), d.get("status_correct"), d.get("fully_correct")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=str(RESULTS / "comparison.json"))
    args = ap.parse_args()

    out = {"set": "questions_public.jsonl (50 questions)",
           "same_for_every_row": {
               "answering_model": "GEN_MODEL (gemini-3.1-flash-lite)",
               "composer_prompt": "COMPOSER_SYSTEM from src/r2/agent.py, imported not copied",
               "output_schema": "Composed from src/r2/agent.py",
               "instrumentation": "src/r2/trace.py -- tokens and latency counted by "
                                  "the same code that counted them for the submission",
               "judge": "src/r2/score.py with JUDGE_MODEL, one scoring per file",
               "graph": "the same TigerGraph r2 graph, same 16,377 chunk embeddings"},
           "pipelines": {}}

    for name, path, retrieval in ROWS:
        if not path.exists():
            print(f"  skipping {name}: {path} not written yet")
            continue
        records = _load(path)
        acc, status_correct, fully = _accuracy(path)
        row = summarise(records, acc)
        row["retrieval"] = retrieval
        row["status_correct"] = status_correct
        row["fully_correct"] = fully
        out["pipelines"][name] = row

    Path(args.out).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")

    cols = [("accuracy_pct", "accuracy %"), ("status_correct", "status ok /50"),
            ("tokens_per_question_avg", "tokens/q"), ("latency_ms_avg", "latency ms avg"),
            ("latency_ms_p50", "p50 ms"), ("llm_calls_per_question_avg", "LLM calls/q"),
            ("tigergraph_queries_per_question_avg", "TG queries/q"),
            ("cost_usd_per_question", "$/q")]
    print(f"\n| pipeline | " + " | ".join(c[1] for c in cols) + " |")
    print("|---" * (len(cols) + 1) + "|")
    for name in ("basic_rag", "graphrag", "graphrag_8_chunks", "agentic_graphrag"):
        row = out["pipelines"].get(name)
        if not row:
            continue
        print(f"| {name} | " + " | ".join(str(row.get(k)) for k, _ in cols) + " |")
    print(f"\n-> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
