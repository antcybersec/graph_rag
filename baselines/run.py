"""Run basic RAG or GraphRAG over the Round 2 questions.

Round 2's submission form asks for accuracy, tokens and latency for basic RAG
and GraphRAG next to the agentic system. A three-way comparison is only worth
reading if exactly one thing differs between the rows, so everything except
the retrieval is shared with the submitted agent, by import rather than by
copy:

    answering model     GEN_MODEL, the same one src/r2/agent.py uses
    composer prompt     COMPOSER_SYSTEM, imported from src/r2/agent.py
    output schema       Composed, imported from src/r2/agent.py
    instrumentation     Trace, imported from src/r2/trace.py -- so tokens and
                        latency are counted by the same code that counted
                        them for the submission, not by a second opinion
    judge               src/r2/score.py, unchanged, run afterwards

Giving the baselines the agent's own 200-line composer prompt makes them
harder to beat, which is the point: a baseline handed a worse prompt measures
prompt tuning and calls it architecture.

What differs, and only this:

    basic RAG   vector search over chunk embeddings -> the chunk text
    GraphRAG    the same vector search -> the entities those documents
                describe -> one hop out (baseline_hop) -> graph facts and
                claims, plus the chunk text
    agentic     plan, route, 32 installed queries, arithmetic done in code

No pipeline here reads the wording of a question for anything but embedding
it, and none of them sees a question id, which is Rule 4's requirement and
also the only way the comparison means anything.

    python -m baselines.run <questions.jsonl> <out.jsonl> --pipeline rag
    python -m baselines.run <questions.jsonl> <out.jsonl> --pipeline graphrag
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

from dotenv import load_dotenv

load_dotenv()

from src.common.llm import embed                      # noqa: E402
from src.r2.agent import COMPOSER_SYSTEM, Composed, _clip   # noqa: E402
from src.r2.conn import get_connection, describe      # noqa: E402
from src.r2.results import rows                       # noqa: E402
from src.r2.trace import QueryLog, Trace              # noqa: E402

RAG_CHUNKS = 12          # the whole evidence budget for basic RAG
GRAPHRAG_CHUNKS = 8      # fewer by default, because the graph facts take the
                         # rest -- but see --chunks: GraphRAG was also run at
                         # 12, the same budget basic RAG gets, so that its
                         # evidence is a strict superset of basic RAG's and
                         # the comparison cannot be accused of starving it
MAX_FACTS = 300          # bound on the hop's output, so a dense event cannot
                         # push the prompt past what the agent itself spends
PASSAGE_CHARS = 1800     # the agent's own clip length, so a passage is a
                         # passage in all three rows


CHUNKS_OVERRIDE = None   # set by --chunks; None means use the per-pipeline default


def _retrieve(tr: Trace, question: str, k: int):
    """Vector search over chunk embeddings -- shared by both baselines."""
    vectors, _ = tr.stage("embed_question",
                          lambda: embed([question], task_type="RETRIEVAL_QUERY"))
    hits = rows(tr.run_query("vector_search_chunks",
                             {"query_vector": list(map(float, vectors[0])), "k": k},
                             tool="vector_search_chunks"), "Res")
    chunk_ids = [h["v_id"] for h in hits if h.get("v_id")]
    docs = rows(tr.run_query("doc_for_chunk", {"chunks": chunk_ids},
                             tool="doc_for_chunk"), "Res") if chunk_ids else []
    return hits, {d["doc_id"]: d for d in docs}


def _passages(hits: list, by_doc: dict) -> tuple:
    parts, citable = [], {}
    if hits:
        parts.append("ARTICLE PASSAGES FOUND BY VECTOR SEARCH:")
    for h in hits:
        doc_id = h.get("doc_id", "")
        title = (by_doc.get(doc_id) or {}).get("title", "")
        parts.append(f"  --- {title!r} doc={doc_id}\n{_clip(h.get('text', ''), PASSAGE_CHARS)}")
        if doc_id:
            citable[doc_id] = title
    return parts, citable


def _citable_block(citable: dict) -> list:
    if not citable:
        return []
    out = ["CITABLE DOCUMENTS (doc_id -- title):"]
    out += [f"  {doc_id} -- {label}" for doc_id, label in citable.items()]
    return out


def rag(tr: Trace, question: str) -> str:
    hits, by_doc = _retrieve(tr, question, CHUNKS_OVERRIDE or RAG_CHUNKS)
    parts = ["ROUTE: basic_rag"]
    passages, citable = _passages(hits, by_doc)
    parts += passages + _citable_block(citable)
    return "\n".join(parts)


def graphrag(tr: Trace, question: str) -> str:
    hits, by_doc = _retrieve(tr, question, CHUNKS_OVERRIDE or GRAPHRAG_CHUNKS)
    parts = ["ROUTE: graphrag_local_search"]

    doc_ids = [d for d in by_doc]
    if doc_ids:
        res = tr.run_query("baseline_hop", {"docs": doc_ids}, tool="baseline_hop")
        facts = []
        for block in (res or []):
            if isinstance(block, dict) and "facts" in block:
                facts = list(block["facts"] or [])
        claims = rows(res, "C")
        sources = rows(res, "SR")
        if facts:
            parts.append(f"GRAPH FACTS, ONE HOP FROM THE RETRIEVED DOCUMENTS "
                         f"({len(facts)} found, {min(len(facts), MAX_FACTS)} shown):")
            parts += [f"  {f}" for f in sorted(facts)[:MAX_FACTS]]
        if claims:
            parts.append("CLAIMS GROUNDED TO THOSE EVENTS:")
            for c in claims:
                parts.append(f"  {c.get('claim_id')} | {c.get('subject')} | "
                             f"{c.get('predicate')} = {c.get('value')} | "
                             f"status={c.get('status')} stance={c.get('stance')} "
                             f"effective={c.get('effective')} source={c.get('source_id')}")
        if sources:
            parts.append("SOURCES BEHIND THOSE CLAIMS:")
            for s in sources:
                parts.append(f"  {s.get('source_id')} | {s.get('title')} | "
                             f"tier={s.get('tier')} ({s.get('tier_name')}) | "
                             f"published={s.get('published_at')}")

    passages, citable = _passages(hits, by_doc)
    parts += passages + _citable_block(citable)
    return "\n".join(parts)


PIPELINES = {"rag": rag, "graphrag": graphrag}


def answer_one(conn, log: QueryLog, pipeline: str, qid: str, question: str) -> dict:
    tr = Trace(qid, conn=conn, query_log=log)
    evidence = PIPELINES[pipeline](tr, question)
    prompt = f"QUESTION: {question}\n\nEVIDENCE\n========\n{evidence}"
    out = tr.generate(prompt, tool="llm_answer", system_instruction=COMPOSER_SYSTEM,
                      response_schema=Composed, pipeline=f"r2_baseline_{pipeline}",
                      call_type="generation")
    # The only post-processing: a status outside the brief's three values is
    # not a status. The agent's further status rules are part of the agent and
    # are deliberately not applied here -- they are what is being compared.
    status = out.status if out.status in ("answered", "partial", "not_in_corpus") else "partial"
    record = tr.answer(status, out.answer, out.explanation, out.citations)
    record["route"] = pipeline
    return record


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("questions")
    ap.add_argument("out")
    ap.add_argument("--pipeline", required=True, choices=sorted(PIPELINES))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--chunks", type=int, default=0,
                    help="override the pipeline's chunk budget (fairness control)")
    args = ap.parse_args()

    if args.chunks:
        globals()["CHUNKS_OVERRIDE"] = args.chunks

    questions = [json.loads(l) for l in open(args.questions, encoding="utf-8") if l.strip()]
    if args.limit:
        questions = questions[:args.limit]

    conn = get_connection()
    log = QueryLog(args.out + ".tgquerylog.jsonl", fresh=True)
    print(f"{args.pipeline} over {len(questions)} questions, graph {describe()}, "
          f"model {os.environ.get('GEN_MODEL', 'gemini-3.1-flash-lite')}")

    t0 = time.time()
    with open(args.out, "w", encoding="utf-8") as fh:
        for i, q in enumerate(questions, 1):
            try:
                record = answer_one(conn, log, args.pipeline, q["qid"], q["question"])
            except Exception as exc:                     # noqa: BLE001
                print(f"  {q['qid']} FAILED: {type(exc).__name__}: {exc}", file=sys.stderr)
                raise
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
            fh.flush()
            print(f"[{i:2d}/{len(questions)}] {q['qid']} {record['status']:14s} "
                  f"{record['input_tokens']:6d}in {record['output_tokens']:5d}out "
                  f"{record['latency_ms']:6d}ms  {str(record['answer'])[:60]!r}")
    log.close()
    print(f"wrote {args.out} in {int(time.time() - t0)}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
