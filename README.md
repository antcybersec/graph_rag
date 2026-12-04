# Agentic GraphRAG over TigerGraph — Round 2

A question-answering system over a fixed corpus of 3,530 documents that
reasons across many of them at once, weighs sources that contradict each
other, distinguishes what was true at one moment from what is true now, and
**says so when the corpus does not contain an answer**.

Round 1's head-to-head study of RAG vs GraphRAG vs agentic retrieval over the
same corpus is in [`docs/round1-results.md`](docs/round1-results.md). This
file describes the Round 2 system.

```bash
./build.sh corpus.jsonl                               # graph up, schema, queries, corpus
./run.sh questions_public.jsonl answers_public.jsonl  # answer a question file
./run.sh questions_hidden.jsonl answers_hidden.jsonl
./ui.sh                                               # the demo page
```

`build.sh` needs **no API key**: the corpus is embedded on-device with
`BAAI/bge-base-en-v1.5`. It writes a `.env` from `.env.example` on first run,
and the settings in it are already the ones every measurement in this
repository was taken with — the code defaults match that file exactly, and
`tests/test_r2.py` fails if the two ever drift apart. Only `run.sh` needs a
key (`GOOGLE_API_KEY` in `.env`); `./offline.sh` replays the submitted answers
with no key and no quota.

It needs **Python 3.10 or newer** (3.12 is what everything here was run on). It
finds one itself — `$PYTHON`, then `python3`, then `python3.13` down to
`python3.10` — because on a stock macOS `python3` is the 3.9.6 from the Command
Line Tools, which is exactly where this used to stop. `PYTHON=python3.12
./build.sh …` forces the choice.

**`build.sh` is safe to re-run, and that is now tested rather than claimed.**
Every row upserts by primary id and all 32 queries are `CREATE OR REPLACE`d and
re-installed; the schema job is `ADD VERTEX`, so it is applied only when the
schema is absent. A full re-load against the already-built graph reproduces
**all 33 numbers** in `data/results/r2/graph_counts.json` byte for byte.
Budget **about 18 minutes**: 5.5 of them are TigerGraph compiling the queries
and the rest is re-embedding all 16,377 chunks. Until 2 Dec none of this was
true — a first build installed no queries and a second build failed outright;
`docs/round2-risks.md` 2af is the postmortem.

---

## How documents become graph data

Everything structural is parsed **deterministically — no model, no extraction
errors.** The infobox at the head of a Wikipedia-style article is a table in
disguise, so it is read as one. 3,530 documents route to exactly one record
type each, so nothing is silently dropped: 2,750 Olympic events, 546 films,
152 people, 39 LA 2028 source records, 43 documents with no infobox at all.

Five layers, each earning its place from a question family that cannot be
reached without it:

| Layer | Vertices | Why it exists |
|---|---|---|
| **text** | `Document`, `Chunk` (+768-dim vector) | Some answers exist only in prose: why a podium changed, why a bout was suspended. |
| **events** | `OlympicEvent`, `Games`, `Sport`, `Venue`, `EventSeries` | `EventSeries` makes "this contest across the years" **one hop** instead of a scan of 2,750 vertices. |
| **medals** | `Athlete`, `Nation` | Two edges, not one — see below. |
| **reference** | `Film`, `Person`, `Office` | Films and political successions, in the corpus since Round 1. |
| **evidence** | `SourceRecord`, `Claim` | The layer Round 2 is actually about. |

**Two medal edges, not one.** A medal line can name a whole squad in a single
string. The nation is always known; the individual is not. So `MEDAL_FOR`
carries every line by nation and `WON` carries only the lines naming one
athlete — which is also what the published answers count when they ask for an
athlete's medals.

**`DISCRIMINATOR` is load-bearing.** TigerGraph keeps one edge per
(from, to, type) unless a discriminator distinguishes them, and this corpus has
357 events awarding two bronzes, frequently to the same nation. Without
`DISCRIMINATOR(medal, recipient)` on `MEDAL_FOR` those two collapse into one
edge and every medal table is quietly short. The same applies to repeated
non-consecutive terms in `HELD_OFFICE`.

355 of those 357 carry two distinct edges in the built graph. The other two are
not a discriminator failure: **43 medal lines across 17 events parse with no
NOC** — the code is glued to the names, as in `CANPatrick Chan, Kaetlyn
Osmond, …` — and `MEDAL_FOR` runs from `Nation`, so a line with no nation
produces no edge at all. It is 0.5% of the medal lines, it touches exactly one
graded question (`r2-pub-007`, which scores 1.0), and it is measured rather
than fixed because the fix changes the graph the submitted answers reproduce
against. `docs/round2-risks.md` 2ag has the whole mapping.

**Source records become claims.** Each of the 39 LA 2028 documents is read
once at build time into claims: who asserted what, about which fact, from
when, whether the document is stating it or merely repeating someone else, and
how much weight its source carries. Extraction is cached by document and
prompt version, so a rebuild is reproducible and costs nothing per question.
**Losing claims are stored on purpose** — an answer has to be able to say *why*
the newest document was wrong, not merely omit it.

A claim is grounded to an event vertex where it can be. That matters more than
it sounds: a jury writes "men's individual sabre" and an aggregator writes
"men's sabre", and grouped by their own strings those are two different facts
with no disagreement between them. Resolving both to the same event is what
makes the contradiction visible — and it is why this is a graph problem.

## The agent's tools

**32 installed GSQL queries.** The agent has no other route to the data, which
is why every database call appears in the trace by name with its parameters and
row count. Grouped by what they are for:

- **Catalogues** — `list_sports`, `list_games`, `list_sources`,
  `series_by_sport`. These are what the model is allowed to choose from.
- **Coverage** — `coverage_check`. The honesty primitive.
- **Events** — `event_lookup`, `events_in_sport_games`, `series_trend`,
  `series_medals`, `neighbouring_edition`.
- **Medals** — `medals_by_nation`, `nation_medals_detail`,
  `medals_by_athlete_at_games`, `athlete_career`, `team_medals_for_name`,
  `repeat_champions`.
- **Entity resolution** — `athlete_search`, `person_search`, `film_search`.
- **Reference** — `films_by_director`, `films_with_figures`, `office_chain`.
- **Evidence** — `claims_for_event`, `claims_by_subject`, `claims_search`,
  `claims_by_slot`, `claims_by_source`, `sources_for_event`.
- **Retrieval** — `vector_search_chunks`, `chunks_containing`,
  `chunks_of_document`, `doc_for_chunk`.

## How it decides what to do next

Six stages. **The model decides what to look up; the graph decides what
exists.**

1. **Plan** — one model call reads the question and returns a route and the
   entities it mentions. It is handed the sports and Games catalogues from the
   graph and may only answer with keys from them; anything else is discarded
   before it reaches a query.
2. **Resolve** — the names in the question become graph keys, but the
   candidates come from the database and the model picks among them. It may
   answer "none of these", which is how a question about something the corpus
   does not cover stops here instead of being forced onto the nearest match.
3. **Check coverage** — the graph is asked whether a document matching what was
   pinned down exists at all. Zero matches is evidence. When a year is missing,
   two checks separate the two reasons: the Games is absent from the corpus, or
   the Games is present and this contest was not on its programme.
4. **Gather** — the route runs its queries. For a disagreement, the claims
   found by name are expanded through `claims_by_slot` to **every** claim
   competing over the same fact before any of them is weighed, because the
   document that overturns a claim may name only the event.
5. **Count** — every counted column is reduced in code: most, fewest, total,
   and *every* holder of a tie. See below.
6. **Answer** — one model call writes the answer from the gathered evidence
   alone and picks its citations from the documents actually retrieved.

### The model is not asked to do arithmetic

Round 1 measured this gap rather than assuming it. On the aggregation and
superlative questions — "which event had the most nations", "how many in all" —
retrieval feeding a model scored **1 of 21**, while the same graph rows reduced
in code scored **21 of 21** (`docs/round1-results.md`). The rows were never the
problem; the step after them was. Round 1's worst regression was the same
shape: three hidden answers of `12`, where 12 was the cap on the evidence and
not the count.

So the gather stage computes it. Where a route returns a counted column — medals
by nation, nations and competitors per event, medals per athlete at one Games,
Games per repeat champion, a film's gross and its gross over its budget — the
reduction is done in Python and lands at the **top** of the evidence block,
labelled as counted rather than written, and the composer is told to quote it
instead of recounting the rows.

Three details that are the whole point:

- **A tie returns every holder.** Asked for "the most", a model names one and
  does not mention that two are level, which is a wrong answer rather than a
  short one. There is a real five-way tie at three Games among the athletics
  repeat champions.
- **`-1` means the article does not state the figure**, and those rows are
  dropped from the arithmetic rather than counted as zero — otherwise "which
  event had the fewest competitors" answers with an event whose article is
  simply silent. The count of dropped rows is stated so the caveat is visible.
- **Currencies are never pooled.** 714,000,000 rupees above 678,000,000 dollars
  is not a bigger film, so gross is tallied per currency.

The computed figures go into the answer record as well as the prompt
(`record["computed"]`), together with the plan, so the arithmetic an answer
rests on is in the submitted file and can be checked without re-running
anything — which is what `python -m src.r2.audit` does.

**Adaptive, with an explicit stopping criterion.** If a route retrieves no
document at all, the agent widens to full-text search before composing. The
composer may also return `enough=false` and buy exactly **one** further round
of retrieval. One, not an open loop: an agent that can always look again never
has to report a gap.

**The honesty gate is deterministic and the model does not get to overrule
it.** Citations not present in the retrieved evidence are dropped. An
`answered` with nothing left behind it becomes `not_in_corpus` — because an
answer no retrieved document supports is the invented answer the brief scores
zero.

### Deciding what to trust

Documents in this corpus disagree, and none of them says so about itself. The
rule, in order:

1. **Authority** — a signed or certified decision outranks an official record,
   which outranks reporting, which outranks an aggregator, which outranks
   somebody's recollection. Inferred from how a document describes its own
   source, using generic signals (*signed*, *jury*, *blog*) rather than a list
   of this corpus's 39 sources, so it generalises to documents we have not
   seen.
2. **What the document says about itself** — a final result beats a draft from
   the same office. The *earliest* such phrase in the document wins, because a
   record states its own standing up front and describes what it replaces
   afterwards.
3. **Effective time** — when the fact took effect.

**Publication time never decides.** Two public questions exist to punish
systems that take the newest document, and in both the newest document is
wrong: a blog that republished a provisional scoreboard, and a directory entry
that recycled a superseded venue allocation.

Three further distinctions, each of which cost a wrong answer while they were
missing:

- **Repeating a claim is not making one.** An operations log that lists two
  reported stoppage durations *in order to say neither could be verified* is
  not asserting either of them.
- **An official non-confirmation outranks a confident witness.** When the only
  record states a value could not be established, a volunteer's notebook does
  not become the answer.
- **Different populations are not a contradiction.** 42 registered entries and
  40 starters are both true.

And one that is a question in its own right: **absence of a record is not a
negative fact.**

## No question-specific rules

Rule 4 forbids regexes on question wording, use of question ids, and answers
built into the code. Here that is structural rather than promised:

- **No code in the answering path inspects the wording of a question.** There
  is no regex over question text, no keyword or substring test, and no branch
  whose condition depends on how a question is phrased. Grep for it.
- The question text is used in exactly two ways, and both treat it as an opaque
  string: it is handed to the model to interpret, and in `_vector_search` it is
  embedded whole — `" ".join([question] + plan.entities)` — as a semantic
  retrieval query. One interprets it, the other measures its distance to
  passages; neither reads what it says. This is stated rather than left for a
  grep to find, because the question text does move and a reader will see it.
- The only values the model may emit are keys the graph has just handed it.
- Deterministic string work happens exclusively on **entity names the model
  extracted** and on **graph keys** — never on the question.
- No question id reaches the agent; `run.py` passes only the text.

That is why the same code answers questions it has never seen: nothing in it is
conditioned on any particular question's wording.

**Two places in this repository do pattern-match on question text, and neither
is in the Round 2 answering path.** Pointing them out is easier than hoping
nobody greps for `re.search`:

- `src/pipelines/` is the **Round 1** study (RAG, GraphRAG, and three agentic
  designs compared head to head). Round 1 permitted it;
  `src/pipelines/jev_planner` and `src/pipelines/event_graph` use it. Round 2
  runs none of this code — `run.sh` imports `src.r2.run`, which imports only
  `src/r2/`. Both files carry a header saying so.
- `scripts/r2_layer_check.py` hard-codes question parameters deliberately. It
  is a development probe that measured whether the parsed records could reach
  the published answers at all, before any graph or agent existed. It is never
  imported by `run.sh` and says so in its first line.

Both are kept because deleting them would erase a reproducible Round 1 result,
not because anything in Round 2 needs them.

## Reproducibility

- **The one model call in the build is cached and committed.** Claim
  extraction over the 39 source records is the only part of ingestion that
  calls a model; `data/results/r2_claims_cache.json` is in the repository, so
  a rebuild produces byte-identical claims rather than 39 fresh extractions
  that might differ. Delete it to re-extract.
- **Locked dependencies** — `requirements.lock.txt` is `pip freeze` from the
  environment that produced both answer files. `requirements.txt` lists the
  direct dependencies.
- **`.env.example`** lists every key. Defaults reach nothing paid: TigerGraph
  Community Edition in Docker, embeddings on-device.
- **Traces are written as the code runs.** `Trace.run_query` and
  `Trace.generate` are the only routes to the database and to a model, so the
  trace cannot be missing a step and the token totals cannot drift from the
  per-step numbers. `trace.verify()` re-checks every record against the
  brief's constraints before a run is considered finished.
- **The query log** is written beside the answers
  (`answers_*.jsonl.tgquerylog.jsonl`), one line per database call with a
  timestamp matching its trace step.
- **metrics.json** is computed from the two answer files and nothing else, so
  the judges' recomputation cannot disagree with it.
- **Both answer files come from one code version.** The public set is not
  resumed from a half-finished run: a judge re-running the command would get
  answers that do not match the submitted ones. A clean 50 costs ~130 requests,
  which is the cheaper mistake to avoid.
- **The hidden set gets an independent check, because it ships with no gold
  answers.** `python -m src.r2.audit <answers.jsonl>` holds each answer against
  the arithmetic its own record carries -- a figure in the answer that the query
  never computed, a tie reported as one holder, a status that contradicts its
  own text, a route whose queries returned nothing -- and prints a worklist,
  worst first. No model, no database, no quota. Round 1 needed exactly this:
  five of its hidden answers were wrong and nothing in the file said so.
- **116 deterministic behaviours are pinned by tests** that need neither:
  `python -m tests.test_r2` prints `116/116 checks passed` in about a second.
  Measured from a fresh `git clone` of the tag with no `.env` in it and the
  Docker daemon stopped, so neither a key nor the database was reachable.
  The count is `grep -c '^def test_' tests/test_r2.py`; the runner collects
  them at call time, so a test that is never run cannot be counted.

### Running it with no API key at all

```bash
./offline.sh "Which nation won the most gold medals in athletics at Paris 2024?"
```

Planning, selection and composition run on a local Ollama model; TigerGraph was
already local and the embeddings were always local BGE, so the whole system runs
with no key and no network. Measured on an M4 with 16GB and `qwen3:8b`: **123s
and two model calls for one question, answered correctly with citations**,
against 16s on Gemini.

This is the fallback and the no-key reproduction path, not how the submitted
runs were produced -- those use one validated configuration, recorded in
`metrics.json`. The two reasons are measured rather than assumed, and both are
written down in `offline.sh`: on five probe questions the local model planned 4
correctly where Gemini planned 5, and it cited all 48 retrieved documents where
the answer rested on far fewer. Accuracy is 40% of the score and citations 10%,
which is why this is insurance and not the default.

RAM is the binding constraint, not speed. TigerGraph holds ~5.6GB and the model
at 12,288 context ~5.9GB, which fits in 16GB; a model left resident beside the
container afterwards OOM-killed it, so `OLLAMA_KEEP_ALIVE=0` unloads it the
moment each call returns.

### One question at a time

```bash
python -m src.r2.ask "Who directed Cocoon?"       # readable, with the trace
python -m src.r2.ask --json "..."                 # the record, as run.py writes it
```

This is the path for the judging call. It takes the question as an argument, so
there is no question id anywhere in it and nothing to look up: the same code
answers an unseen question and a question from the public set.

## Against basic RAG and GraphRAG

Same 50 public questions, same answering model, same judge. A comparison is
only worth reading if one thing differs between the rows, so `baselines/`
takes everything else from the submitted agent **by import rather than by
copy** — the 200-line composer prompt, the output schema, and `Trace`, which
is the code that counted tokens and latency for the submission itself.
Giving a baseline a thinner prompt measures prompt tuning and calls it
architecture.

| pipeline | accuracy | fully correct | status correct | tokens/q | latency avg | $/q |
|---|---|---|---|---|---|---|
| basic RAG | 61.2% | 22/50 | 33/50 | 9,252 | 4.7s | $0.00099 |
| GraphRAG | 63.3% | 23/50 | 38/50 | 12,774 | 4.7s | $0.00134 |
| **agentic GraphRAG** | **93.9%** | **44/50** | **49/50** | 10,506 | 18.2s | $0.00114 |

Only the retrieval differs. Basic RAG runs a vector search over the chunk
embeddings and reads the text. GraphRAG runs the same search, resolves the hit
documents to the entities they describe, takes one hop out through
`baseline_hop`, and gets the graph facts and claims **in addition to** the same
twelve chunks — a strict superset of basic RAG's evidence. The agentic row
plans, routes to the 32 installed queries, and does its arithmetic in code.

Three things worth reading off that table.

**The graph is worth two points. The agent is worth thirty.** 61.2 → 63.3 for
adding a knowledge graph; 63.3 → 93.9 for planning over it and taking the
arithmetic out of the model. Round 1 found the same shape on a different
corpus, where RAG and GraphRAG tied exactly and the agent took it to 99%.

**The widest gap is knowing when to stop.** 33 → 38 → 49 of 50 statuses.
Deciding that the corpus does not contain the answer is not a retrieval
problem, and no amount of better retrieval fixes it.

**It is more accurate *and* cheaper than the GraphRAG baseline** — 10,506
tokens a question against 12,774, $0.00114 against $0.00134. Retrieving
precisely costs fewer tokens than stuffing twelve chunks into a prompt. What
it actually pays is latency: 18.2s against 4.7s, for 2.42 model calls and 8.88
graph queries instead of one and three. That is the trade, and it is a real
one.

A fourth row is in `data/results/r2/comparison.json` and is not in the table
above only because it is a variant rather than a pipeline: GraphRAG on **8**
chunks instead of 12 scores **53.5%**, below basic RAG. That was the first way
it was run, and the graph facts were displacing the chunk text rather than
adding to it. Two questions that it got wrong and basic RAG got right recover
at 12 chunks. The failed configuration is published rather than dropped —
see `docs/round2-risks.md` 2ai for the confound and the control, including the
tidy wrong conclusion it nearly produced.

Reproduce the whole table:

```bash
python -m baselines.queries                     # installs baseline_hop, ~40s
python -m baselines.run questions_public.jsonl data/results/r2/baseline_rag_public.jsonl       --pipeline rag
python -m baselines.run questions_public.jsonl data/results/r2/baseline_graphrag12_public.jsonl --pipeline graphrag --chunks 12
python -m src.r2.score questions_public.jsonl data/results/r2/baseline_rag_public.jsonl
python -m src.r2.score questions_public.jsonl data/results/r2/baseline_graphrag12_public.jsonl
python -m baselines.compare                     # -> data/results/r2/comparison.json
```

### Where the per-question cost actually goes

Someone who read the Round 1 write-up left a comment pointing out that the
accuracy decomposition and the cost decomposition run in opposite directions: the graph is paid once
and amortised, the planner is charged on every request. That is right, and on
this corpus it is bigger than it sounds. Measured across all 100 answered
questions, from the traces in the submitted files:

| stage | calls/q | tokens/q | share of tokens | ms/q | share of latency |
|---|---|---|---|---|---|
| compose the answer | 1.10 | 7,404 | 72.3% | 9,704 | 47.4% |
| **plan the retrieval** | 1.00 | 1,914 | 18.7% | 8,450 | **41.3%** |
| typed selection | 0.32 | 918 | 8.9% | 1,971 | 9.6% |
| all 8.6 TigerGraph queries | — | 0 | 0% | **319** | **1.6%** |

**The database is not the cost.** 319 milliseconds a question buys 8.6
installed queries; the two model calls wrapped around them buy the other 98%.
And ingestion is free in the same sense: parsing is deterministic, the 16,377
embeddings are computed on-device, and the only model calls in the whole build
are 39 claim extractions whose cache ships in the repository — so rebuilding
this graph from a clean clone costs **zero** model calls.

Round 1 measured that a generative planner can be swapped for typed selection
at unchanged accuracy. That has **not** been measured here and this repo does
not claim it transfers — Round 2 questions carry a status judgement Round 1's
did not, and that judgement is made in the composer. But the prize is sized:
18.7% of tokens and 41.3% of latency, against a number to beat of 49/50
statuses. See `docs/round2-risks.md` 2aj, which also reports how many
questions fell outside the typed schema — including on the hidden 50, which
were written by the organisers and which this system had never seen.

## What a re-run gives you

Every figure above comes from **one run**. The build, the parsing, the
arithmetic and the honesty gate are deterministic and reproduce byte for byte;
the planner and the composer are model calls and do not. Repeatability is 15%
of this round, so the size of that is measured here rather than left for a
judge to discover.

**15 independent re-runs of the submitted code** on the public half — same
corpus, same graph, nothing changed between them. 750 questions, no failures:

| | submitted run | re-runs: mean | sd | range | submitted beats |
|---|---|---|---|---|---|
| accuracy | **93.9%** | 92.04% | 1.69 | 89.5–95.1 | 13 of 15 |
| status correct | **49/50** | 47.07 | 0.70 | 46–48 | **15 of 15** |
| citation recall | 0.900 | 0.903 | 0.015 | 0.877–0.920 | 6 of 15 |
| citation precision | **0.945** | 0.932 | 0.013 | 0.900–0.945 | 13 of 15 |

**The submitted file is a favourable draw, and we would rather say so than be
caught at it.** A judge who re-runs should expect roughly **92% accuracy and
47 of 50 statuses**, not 93.9% and 49 — and 3 of the 15 draws came in below
90.5%. The one number that is not luck is citation recall, which sits on its
mean.

The rule was written down before any of these runs
(`docs/round2-risks.md` 2y): **the submitted files are not replaced whatever
the re-runs score.** Reporting the best of several runs as "the" result is
exactly what a 10% honesty weight exists to catch, and the pre-registration is
what makes this table worth reading. Every figure is `score.py`'s own, read
from each draw's `score.json`, because that is what a judge recomputing will
run.

**The grader is barely the variance — and the first version of this paragraph
said so too confidently.** One unchanged answers file scored three times gave
92.64 / 92.70 / 92.72%, sd 0.021, and that was generalised into "re-scoring the
submitted file reproduces 93.9% to within 0.1". **That file was not this one,
and the claim had never been run against the file it was about.** Scored on the
submitted file four times (2 Dec): **93.9 — the committed figure — then 93.3,
93.9, 93.5.** Mean 93.65, sd 0.26, so the honest claim is **within 0.6, not
0.1**, and 93.9 sits at the top of the range rather than the middle of it.

Everything else reproduces exactly in all four passes: 44 fully correct, 49 of
50 statuses, citation recall 0.900, precision 0.945. The entire gap is one
question. `r2-pub-041` grades 0.80 on two passes and 0.50 on the other two:
our answer reaches the right verdict and the right reasoning about authority
but omits two facts the key names, so both grades are defensible and the lower
one is arguably the fairer. It remains true that re-*answering* moves the
number far more than re-grading does — sd 1.69 against 0.26 — but "to within
0.1" was an extrapolation, not a measurement.

**What survives a re-run unchanged**, over all 50 questions. Both columns are
the **re-runs only** — the submitted file is not one of the runs being compared,
on either half, which is the same convention
`data/results/r2/repeatability.json` uses:

| | public (15 runs) | hidden (3 runs) |
|---|---|---|
| status, any two runs agree | 97.3% (worst pair 92%) | 97.3% (worst 96%) |
| citation set, any two runs agree | 87.4% (worst 76%) | 82.0% (worst 78%) |
| route identical in every run | 46/50 | 48/50 |
| computed arithmetic identical | 42/50 | 48/50 |
| answer wording identical | 0/50 | 1/50 |

An earlier version of this table put the submitted file into the hidden column
and counted four runs, which read 98.0% and 84.3% — higher on both, and
inconsistent with the public column beside it and with the committed artifact.
Counting the re-runs alone is the stricter and the comparable number.

Five questions ever change status in 15 public runs. Where `computed` differs
it is because the planner chose a different route, not because a count came out
differently — **the arithmetic is deterministic given the plan**, which is the
point of doing it in code.

The hidden half has no gold answers, so only its repeatability is measurable;
it is as stable as the public half, and its status mix (42 answered, 4 partial,
4 not_in_corpus) is reproduced by every re-run.

All of this is in `data/results/r2/repeatability.json`, per draw.

**One thing worth ruling out, and we did.** The submitted run used a free-tier
key and these re-runs a paid one, so a serving difference would have been a
tidier explanation than a one-in-fifteen draw. It is not the explanation: two
free-tier runs of the 15 questions that hold the gap got **20 of 27 statuses
right (74.1%) against the paid draws' 82.2%**. There is no free-tier advantage —
if anything the free tier is worse, and it is markedly less reliable (a full
free-tier control run aborted on eight provider 5xx, against zero failures in
750 paid questions). So the status advantage is a favourable draw and nothing
else, and the expectation above holds on either key. Details in
`docs/round2-risks.md` 2ae.

## A note on the latency figures

`latency_ms` is wall clock from receiving the question to returning the
answer, as the brief defines it. On a free-tier API key that includes
**rate-limit pacing**: calls to the model are spaced by
`LLM_MIN_INTERVAL_SEC` (4.5s) to stay under the per-minute cap, and that sleep
happens inside the call.

The pacer is one module-global keyed by model (`src/common/llm.py:174-194`),
so the interval is enforced before *every* call, including the first of each
question — it is not reset per question. But the wait is only whatever is left
of the interval, and the graph work between two calls eats into it: it does not
cover 4.5s, though, because a question's whole database bill is about 100ms
(see the breakdown below). So the pacing inside a question's
latency is **between `4.5s x (llm_calls_per_question - 1)` and
`4.5s x llm_calls_per_question`** — the lower bound is what to subtract to be
safe, and it understates how much of the figure is waiting rather than work.
Both bounds are auditable from `llm_calls_per_question_avg` in `metrics.json`.

**On a paid key the pacing goes to zero, and that is now measured rather
than asserted.** The same code, same prompts, same token counts, over the
15 re-runs described above:

| | submitted (free tier) | 15 paid re-runs |
|---|---|---|
| `latency_ms_avg` | 18,216 | **4,624** |
| `latency_ms_p50` | 10,008 | **2,860** |
| `latency_ms_p95` | 47,528 | **7,698** |
| 50-question run | 911 s | **175 s** |
| `llm_calls_per_question_avg` | 2.42 | 2.43 |
| `cost_usd_per_question` | $0.00114 | $0.00112 |

The call count and the cost are unchanged, which is the whole point: the
latency was waiting, not work. The submitted answer files remain the
free-tier run — they are not re-generated to claim the better figure,
because a re-run would resample accuracy and status too (`docs/round2-risks.md`
2ac). Per-draw numbers are in `data/results/r2/repeatability.json`.

**Where the 911 seconds actually went**, summed from the `ms` on every trace
step in `answers_public.jsonl` — so a judge recomputes it rather than taking
it:

| | calls | total | share | median |
|---|---|---|---|---|
| model: `plan` | 50 | 444.9s | 48.8% | 4,287ms |
| model: `llm_answer` | 55 | 349.0s | 38.3% | 4,862ms |
| model: the `select_*` resolvers | 16 | 99.2s | 10.9% | ~3,200ms |
| local embedding of the question | 6 | 12.3s | 1.4% | 201ms |
| **every TigerGraph query** | **444** | **5.1s** | **0.6%** | **7ms** |

The database is **0.6% of the measured wall clock**, and the three model stages
are 98%. On the free tier most of those three are the 4.5s pacer rather than
work, which is why the same code measures 4.6s a question on a paid key.

The query log says the same thing on its own: across its 447 lines -- the 444
belonging to questions plus three catalogue reads at startup -- the median call
is 7ms, the mean 11ms, the 95th percentile 34ms and the slowest single call
103ms, including the substring scan over all 16,377 chunks. Not one returned an
error.

An earlier version of this paragraph said the queries "return in 100-300ms
each". That is an order of magnitude too slow -- wrong in the direction that
undersells the database -- and exactly one of the 447 calls falls in that band.

`tigergraph_queries_per_question_avg` is a **mean of 8.88, and a median of 4**
— worth stating together, because the mean is one route. The `evidence` route
is 10 of the 50 public questions and 59% of all 444 queries, averaging 26.2
per question against 3.0 for `athlete` and 3.1 for `sport_games`. That is the
route that cross-checks documents against each other — which claims concern
the same slot, which supersedes which — so it is where the question count
*should* concentrate. A question answered from one tally costs four queries.

Every figure in that paragraph is the count of trace steps carrying a
`tigergraph` field, which is what `src/r2/metrics.py:96` counts, so it
recomputes from `answers_public.jsonl` alone. An earlier version of this
paragraph read 8.36 / 9 questions / 52% / 24, from a run that predates the
submitted file.

## Known risks

A ranked audit of what could get this rejected or cost it the top place —
what each would cost, the evidence, and what was done — is in
[`docs/round2-risks.md`](docs/round2-risks.md). Four of the ten are closed,
three wait on the next measured run, three are process rather than code.

## Layout

```
src/r2/
  parse.py      corpus -> records, deterministically
  schema.py     14 vertex types, 16 edge types, 3 discriminators
  queries.py    the 32 installed queries: the agent's entire tool surface
  load.py       schema, structure, documents, chunks, evidence
  claims.py     source records -> claims; claims -> one resolved answer
  authority.py  how much weight a source carries, read off its own description
  agent.py      plan, resolve, check coverage, gather, answer
  trace.py      the per-question trace and the only route to the DB or a model
  run.py        a question file -> an answer file
  score.py      our answers vs the published key (never used while answering)
  metrics.py    metrics.json, from the answer files alone
  ui.py         the demo page
  ask.py        one question from the command line, with its trace
  audit.py      an answer file checked with no model and no database
  repro.py      a submitted answer re-answered, and whether it reproduced
  conn.py       Community Edition or Savanna, from identical code
baselines/        outside src/ on purpose: it imports the agent, nothing imports it
  queries.py    baseline_hop -- the one generic 1-hop query GraphRAG needs
  run.py        basic RAG and GraphRAG, sharing the agent's prompt and metering
  compare.py    comparison.json, from the three answer files alone
tests/
  test_r2.py   116 checks on the parts that decide accuracy, honesty and repeatability
build.sh run.sh ui.sh offline.sh finish.sh
```
