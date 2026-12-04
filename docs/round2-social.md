# Round 2 social posts

## LinkedIn

The TigerGraph Agentic GraphRAG Hackathon asked for something most write-ups
skip: report your numbers for plain RAG and GraphRAG too, same questions, same
model.

So I did, and the knowledge graph was worth 2 points.

  basic RAG         61.2%   33/50 statuses right
  GraphRAG          63.3%   38/50
  agentic GraphRAG  93.9%   49/50

Adding a graph: +2.1. Putting an agent on top of it: +30.6.

The baselines got my best prompt — they import the agent's own 175-line
composer prompt, output schema, metering and judge, so the only thing that
differs between those rows is the retrieval. Handicap your baseline and you
have measured your prompt, not your architecture.

Two things I did not expect:

1. The gap is widest on knowing when to STOP. Every question can be
unanswerable, and the corpus is sometimes silent. 33 → 38 → 49 of 50. You
cannot fix that by retrieving more, which is why the baselines stall in the
low 60s whatever you feed them.

2. The agent is CHEAPER than the GraphRAG baseline — 10,506 tokens a question
against 12,774. Retrieving precisely beats stuffing twelve chunks into a
prompt. It pays in latency instead: 18.2s against 4.7s. That is the real
trade.

And the part I nearly got wrong. My first GraphRAG run scored 53.5%, BELOW
plain RAG, and I had a tidy explanation ready that happened to flatter my own
thesis. It was a config bug: plain RAG was getting 12 chunks and GraphRAG 8,
so the graph facts were displacing the text rather than adding to it. At equal
budget it scores 63.3% and both of my star examples flip from 0.0 to 1.0.

I published the failed configuration next to the good one. A comparison that
shows only the friendlier of two runs isn't a comparison.

Repo, answer files, query logs and the script that regenerates every number:
https://github.com/antcybersec/graph_rag

The long version, including where the per-question cost actually goes:
https://dev.to/anant_kumar_bf65d0d3994d3/the-knowledge-graph-was-worth-two-points-taking-the-arithmetic-away-from-the-model-was-worth-24n3

#TigerGraph #GraphRAG #KnowledgeGraph #RAG #AIEngineering

---

## X / Twitter

Hackathon asked me to report plain RAG and GraphRAG alongside my agent, same
model, same questions.

basic RAG        61.2%
GraphRAG         63.3%
agentic GraphRAG 93.9%

The graph was worth 2 points. The agent on top of it was worth 30.

🧵

---

My baselines got my best prompt — they literally import the agent's composer
prompt, schema, token metering and judge. Only the retrieval differs.

If your architecture only beats a handicapped baseline, you measured your
prompt.

---

First GraphRAG run came in at 53.5% — below plain RAG — and I had a tidy
explanation ready that flattered my own thesis.

It was a config bug. Plain RAG got 12 chunks, GraphRAG got 8. The graph facts
were displacing the text, not adding to it.

At equal budget: 63.3%.

---

Where the real gap is: knowing when to STOP.

Statuses right (is this even answerable from the corpus?):
33 → 38 → 49 of 50

That is not a retrieval problem. No amount of better retrieval fixes it.

---

The surprise: the agent is CHEAPER than the GraphRAG baseline.

10,506 tokens/q vs 12,774.

Retrieving precisely < stuffing 12 chunks into a prompt.

It pays in latency: 18.2s vs 4.7s. That's the trade.

---

My headline is 93.9% and it is the top of two ranges, so I'll say it myself:
15 re-runs average 92.0%. Re-grading the same file 4× gives 93.3–93.9.

Code, answers, logs, and the one command that regenerates the table:
https://github.com/antcybersec/graph_rag
