# What could get us rejected, or cost us first place

Ten risks, ordered by **expected score impact**, not by how alarming they
sound. Each says what it would cost, what the evidence is, and what was done.
Four are closed, three are measurement-dependent and open until the next run,
three are process rather than code.

The weights that make this ranking: hidden-set accuracy **40%**, repeatability
**15%**, live judging **15%**, honesty **10%**, citations **10%**, efficiency
**10%**.

---

## 1. Both answer files incomplete at the deadline — *fatal*

**Cost:** everything. Two of the six deliverables are the answer files.

**Evidence:** the free Gemini tier allows 500 requests/day per model. Three
restarted public runs plus smoke tests plus a scoring pass spent it, and the
last run died at question 26. 25 of 50 public answers exist; the hidden set
has not been run.

**Done:** `run.py` now stops dead on a quota error instead of writing a
placeholder for every remaining question, `--resume` finishes a half-run
without paying for it twice, and `finish.sh` waits for the quota with one
cheap probe every ten minutes, then runs both sets, scores, measures and
validates unattended.

**Open:** run it. ~260 requests for a clean 50 + 50, inside one day's 500.

**Measured 22 Nov, and WRONG -- corrected 24 Nov.** The claim was that the
daily cap is per model, so the judge id `gemini-3.1-flash-lite-preview` had its
own 500/day pool and scoring was free. Two things are wrong with it. Google's
rate-limit page says limits are "applied per project, not per API key" and
says nothing about two model ids getting separate daily allowances; it
publishes no free-tier requests-per-day figure for any Gemini 3.x Flash Lite
id at all, so the 500 was never a documented number for this model. And
measured directly: 121 + 117 + ~72 + 61 = **~371 answering calls inside one
Pacific day** (timestamps checked, no reset between them) were enough to
return `429 RESOURCE_EXHAUSTED`. Budget judge calls against the same pool and
plan on ~350 usable calls a day, not 500. The judge setting was also not in
effect for the committed score -- see the self-grading entry below. The run plan for the day is ~240 requests on the
answering model (both sets, now that `event_series` costs one model call fewer)
and ~50 on the judge, against 500 each. The exhausted quota returns at **13:36
IST on 23 Nov**, which is not a guess: the 429 body carries
`retryDelay: 56168s`.

**Changed 22 Nov:** the public set is no longer resumed. Both files must come
from one code version or a judge re-running the command gets answers that do
not match the submitted ones, and the evidence block has changed since the
first 25 answers were written. A clean 50 costs ~130 requests and buys a file
that reproduces, which is the better trade. `finish.sh` also waits on a
`.freeze` file now, so a run cannot start while the agent is still being
edited.

## 2. Answers that cannot be reproduced in the judging call — *fatal*

**Cost:** the brief is explicit — "answers that your system cannot reproduce
… are disqualified."

**Evidence:** reproduction needs three things at once: the container up with
the graph loaded, quota available, and the submitted traces matching. Each is
a single point of failure and the first two both failed at least once today.

**Done:** the graph lives in the named volume `tg_r2_data`, so it survives a
container restart and the demo never depends on a rebuild. `finish.sh` starts
the container and waits for `gadmin status` to report Online rather than for
the port. The per-call provider split (risk 9) is a tested fallback if the
main provider is exhausted on the day.

**Closed on the quota leg, 22 Nov:** there is now a path with no provider at
all. `./offline.sh "<question>"` runs planning, selection and composition on a
local Ollama model; TigerGraph was already local and the embeddings were always
local BGE, so the whole system runs with no key and no network. Measured on an
M4/16GB with `qwen3:8b`: **123s and 2 model calls for one question, answered
correctly with citations**, against 16s on Gemini. RAM is the binding
constraint, not speed — TigerGraph holds ~5.6GB and the model at 12,288
context ~5.9GB, which fits; at 20,480 context (the Round 1 default) the run was
OOM-killed.

Two measured limits keep this as insurance rather than the default, and both
are worth stating to a judge rather than hiding: on five probe questions
`qwen3:8b` planned 4 correctly where Gemini planned 5 (it routed "athletes who
won medals at more than one Games" to the single-athlete route), and it cited
all 48 retrieved documents where the answer rested on far fewer, which costs
citation precision. `llama3.2:3b` was tried first and is not good enough — it
got 2 routes of 5 and dropped the slots the query needs.

**Closed on the measurement leg, 23 Nov:** "showing the traces match" was a
thing to be done by eye, which is the wrong way to hold a fatal risk.
`python -m src.r2.repro <questions> <answers> --qid <id>` re-answers a
submitted question and returns one of three verdicts. It cannot be byte
equality — the composed sentence is model-written, and two runs of a perfectly
repeatable system word it differently — so what it compares is everything the
score is computed from: the status, **every number in the answer in order**,
the citation ids as a set, and the route with its sequence of TigerGraph
queries.

- `MATCH` — status, figures and citations all identical
- `CLOSE` — status and figures identical; citations or wording moved
- `DIFFERENT` — a status or a figure moved, and it exits non-zero

The figures check is the one that matters. Every count, argmax and tie is done
in code from graph rows, so a figure that moves between two runs means
something non-deterministic is feeding the arithmetic and the submitted answer
was luck — which is exactly how the `films_with_figures` `LIMIT 200` bug was
found, by hand, after it had already changed one answer twice.

**Open:** rehearse twice — once asking unseen questions through `./ui.sh` or
`python -m src.r2.ask "..."`, once running `src.r2.repro` on two hidden-set
answers. **Keep the day's quota in reserve: live questions cost ~40 requests,
a batch run costs 260** — or run the live questions through `./offline.sh` and
spend none. Note that a reproduction run has to use the same provider as the
run that wrote the file; `repro` prints the provider it used and says so when
it is not `google`.

## 2b. Citations on the evidence route — *measured 23 Nov, open*

**Cost:** citations are 10% of the score.

**Measured on the 50 public answers of the 23 Nov run**, against the key's
`gold_doc_ids`: **recall 0.883, precision 0.919** over the 48 questions that
have gold documents. 17 of the 48 are imperfect, and the misses are not spread
evenly — they are two distinct patterns:

- **The evidence route under-cites.** 9 of the 11 questions that lost a gold
  document are `evidence`, each missing one or two of the source records in a
  disagreement. r2-pub-048, 049 and 050 all cite the official record and miss
  the rival claims, even though the composer prompt says to cite every source
  in a disagreement. It is not the gate discarding them: **zero citations were
  dropped on the whole run**, and the rival records are registered as citable
  by `_cite`. The composer was shown them and chose one.
- **The medal routes over-cite.** 30 spurious citations, 26 of them from three
  `sport_games` questions: r2-pub-006 cites 18 documents where the key wants 8,
  r2-pub-033 cites 14 where it wants 4. It cites every event in the sport
  rather than the events the answer rests on.

**Candidate fix, not attempted yet, and the reason:** the graph knows which
claims concern the same slot and which `SUPERSEDES` which, so code could
complete a citation set the way code already does the arithmetic — cite one
member of a disagreement and the rest come with it. That is the right shape of
fix and it is deterministic. It is not in this run because it trades recall
against precision and both are scored, and measuring the trade costs a full
paid run. One day's quota buys one run, and the day it was found the budget was
already committed to the four status errors, which are worth more. **Measure
it on a fresh day's quota before shipping it.**

## 2c. What a half run bought — *measured 23 Nov, two fixes applied*

The day's remaining quota was spent re-measuring the public set after the
passage-per-document change, because that change touches every question that
reads article text and seven targeted checks are not a regression test. The
run stopped at **28 of 50** on the provider's daily limit. Scored against the
key the free way — status and `gold_doc_ids`, no judge calls — the 28 gave:

| | committed run | re-run |
|---|---|---|
| status correct | 27/28 | 26/28 |
| citation recall | 0.970 | 0.896 |
| citation precision | 0.872 | 0.902 |

One fix, two regressions, and both regressions were worth more than the noise
they looked like:

- **r2-pub-023 was fixed, but not by the change that was aimed at it.** The
  trace shows the route stayed `event_series` and the *widening fallback* read
  the prose after the first pass came up empty. The planner rule added the
  same day — "a *why* question always wants prose" — contributed nothing here.
- **r2-pub-022 was broken by that planner rule.** It asks why Romankov was
  absent from the 1984 men's foil. The committed run planned route `evidence`,
  found the claim in Q5443136 and answered correctly. The re-run planned route
  `text` with `wants_prose: true`, found nothing, and reported the corpus
  silent. The rule said a *why* question wants prose; the route list says
  `text` is "the prose of an article"; the planner joined them. The flag was
  never meant to pick a route, and the widening fallback means it does not
  need to. Fixed by saying so in the prompt — the flag never decides the
  route — and by demoting `text` in the route list to the last resort, for a
  question that names nothing the graph is organised by.
- **r2-pub-007 was right and scored `partial` anyway.** "Japan dominated judo
  at the 2020 Summer Olympics with 9 golds" — correct nation, correct figure,
  both computed in code — with **zero citations**, because the composer
  offered the literal string `sport_games` where a document id belongs. The
  gate dropped it correctly and demoted the answer, which is the right call in
  general (see r2-pub-029) but not here: when code did the arithmetic, the
  documents it counted over are known exactly. So the gate now substitutes the
  retrieved set when a tally is behind the answer and nothing else survived,
  bounded at 25 documents — the largest gold set in the public key is 16, and
  a comparison route can retrieve hundreds, where citing all of them would buy
  a citation mark with a precision one. This is the narrow, strictly
  non-regressive corner of the 2b fix: it only fires where the behaviour today
  is zero citations.

**The lesson that generalises:** a prompt rule written to fix one question was
measured, on a different question, to cost more than it gained — and the
question it was written for had already been fixed by a code change. Seven
targeted checks said 6/7. Twenty-eight measured questions said the net was
negative. Targeted validation cannot see a regression it did not aim at.

**Caveat on these two fixes:** both are verified by unit tests (63 checks, no
model, no database) and by reading the traces. Neither has been through a
paid run — quota was exhausted at the moment they were written. They are the
first thing the next full re-run has to confirm, specifically r2-pub-022 back
to route `evidence` and r2-pub-023 holding `answered`.

### A test-suite bug found while writing those tests

`CHECKS` in `tests/test_r2.py` was a module-level list built at import time,
so any check written below that line was collected before it existed and
silently skipped — four new ones, with the suite still reporting all green.
Collection now happens inside `main()`, so a check counts wherever it is
written in the file. Worth recording because a test suite that under-reports
its own size is the one kind of bug the suite cannot catch.

## 2d. What an audit of the unrehearsed 30% found — *24 Nov, seven defects*

Accuracy had been measured to death and the two criteria worth 30% together,
repeatability and live judging, had never been rehearsed once. Auditing them
found seven defects, every one of which would have been visible to a judge and
none of which any accuracy measurement could have surfaced.

**The arithmetic that justified looking there.** Of 4.19 accuracy points lost
across 7 public questions, 2.0 were already fixed, 1.5 is the pub-048/049
borderline where the model sits near even, and the three never-examined
questions are worth **0.69 points — 0.55% of the final score**. Thirty points
sat untested. Chasing accuracy was the expensive way to win a rounding error.

### 1. The reproduction tool disclaimed every reproduction it performed

`repro.py` compared the provider against the literal `"google"`. Nothing in
this project is ever `"google"` — the default is `gemini` in `llm.py` and
`trace.py`, `.env.example` says `gemini`, and **all 238 model steps across both
submitted answer files record `gemini`**. So the tool printed "this is not the
provider the submitted file was produced with, so a match here is evidence
that the arithmetic is deterministic, not that the submitted answers
reproduce" on every run, including the only configuration where that sentence
is false. On a judging call, on the 15% criterion, built to answer "show me
this reproduces". It now reads provider and model out of the submitted record,
which cannot drift. Five tests covered `compare()`'s verdict logic and none
touched the provider line; that is how it survived.

### 2. The reproduction gate compared two of the four things it promised

`compare()`'s docstring names status, figures, citations and retrieval as the
four that must not move. The verdict used two. Verified by calling it
directly: **"France won 13 silver medals" against "Italy won 13 silver
medals" returned `MATCH`** — `figures()` extracts only digits, so the identity
of the entity an answer names was never compared. For a system whose central
claim is that code does every count, argmax and tie, a reproduction check
blind to which holder won checks the easy half. A changed route and a halved
citation set also passed as `MATCH`, while "returns no `DIFFERENT`" is the gate
the submission doc shows a judge.

`names()` now compares stated proper names, treating a *substitution* as
`DIFFERENT` and an *addition* as a rewording, so "Japan" against "Japan (JPN)"
still matches. That asymmetry is deliberate: a check that cries wolf gets
ignored, which is exactly what happened to the provider disclaimer.

### 3. A fresh clone was not the system that was measured

`.env` is gitignored and `load_dotenv()` only finds it on the machine that
wrote it, so for anyone cloning the repository **the code defaults are the
configuration** — and they had drifted in five places: embeddings to
`gemini-embedding-001` instead of local BGE, the answering model to
`gemini-3.8-flash` which was never measured, plus the pacing and timeout the
reported efficiency figures came from.

The embedding default is the dangerous one because it does not fail. With a
key exported it embeds all 16,377 chunks at the same 768 dimensions into a
different vector space from the graph's, nothing errors, and `vector_search`
quietly returns noise — a judge sees a working build answering worse than the
submission, with no error explaining why. Defaults now equal `.env.example`,
`build.sh` writes a `.env` on first run, and a test fails if they ever
disagree, verified by reintroducing the drift and watching two checks fail.

### 4. The 91.6% was graded by the model that wrote the answers

`score.py` read `JUDGE_MODEL` at module scope, but the project's only
`load_dotenv()` lives in `src/common/llm.py`, which `score.py` imports lazily
*inside* the judge function. The read returned `None` and the fallback silently
took `GEN_MODEL`. `answers_public.jsonl.score.json` records `judge_model:
gemini-3.1-flash-lite` — the model that wrote all 121 steps it graded — while
`metrics.json` asserted a judge "different from the one that produced the
answers". Three committed statements were false.

A consequence worth keeping in view: **every per-question note in that score
file was written by a self-grading judge**, so they are weak evidence. One
such note described pub-049 as "an invented claim that LA28 archery operations
made a statement". The cited source `SYN-LA28-S028` *is* from LA28 archery
operations and *does* say "no official duration was recorded" and that the
reports "could not be verified" — the answer was a fair paraphrase and the
note was wrong. pub-049's failure is its status, nothing worse. Acting on that
note would have spent a run chasing a defect that does not exist.

### 5. A limit over an unordered select, still live

`chunks_containing` had `LIMIT k` with no `ORDER BY`, over the query that feeds
the whole lexical path, with `k=12` that a common fragment overflows easily.
This is the defect class the project already knew — `films_with_figures`
carries no limit at all because `LIMIT 200` over ~250 unordered rows changed
an answer between runs — sitting unfixed one query over.

Ordered by `ord ASC, chunk_id ASC`: position first rather than `doc_id` first,
because the caller keeps one passage per document, so ordering by position
takes the opening chunk of *every* matching document before the second chunk
of any. Measured after reinstalling all 32 queries: `"100 metres"` returns 12
chunks from **12 distinct documents** where before it was an arbitrary 12,
`"Cocoon"` 10 from 7 matching this query's own documented count, and three
successive calls return byte-identical rows. It improves retrieval as well as
repeatability. `_lexical_search` also sorts before capping, since the query's
order does not fix which chunk represents a document.

### 6. The live-demo path failed with a traceback instead of a reason

`offline.sh` — which genuinely plans, retrieves and composes an answer to an
invented question with no key and no network, and is the strongest asset for
the call — died on a fresh clone with "No such container: tigergraph". It ran
`docker start` with no `docker ps -a` check that `build.sh` has had all along.
It now says the graph must be built first and deliberately does **not** create
the container: `docker run` would bring up an empty graph, and an empty graph
does not look broken — it answers everything "not in the corpus", which reads
as a working system being confidently wrong.

A dead Docker daemon and an unbuilt graph both surface from `docker ps` as the
same failure, so the first was reported as the second, advising a rebuild when
the fix is starting Docker. A blank `GOOGLE_API_KEY` reached the Google client
as `ValueError: No API key was provided` — the empty string is falsy, so it
resolves to `None` rather than raising `KeyError` — and sat under a
five-attempt exponential retry: a config error cost ~30 seconds and five
identical failures before any message. Now one attempt, measured 0.00s,
printing the two ways to proceed.

### 7. The test suite under-reported its own size

`CHECKS` was a module-level list built at import time, so four checks written
below that line were collected before they existed and silently skipped while
the suite reported all green. Collection moved into `main()`. Worth recording
because a suite that cannot count itself is the one bug it cannot catch.

### Deliberately not fixed, and why

- **pub-013's over-answering** (0.12% of the final score). The athlete route
  calls `team_medals_for_name` unconditionally and the composer prompt invites
  the extras with "if you include them at all". A fix means a second composer
  edit in the same run as the Rule 4 removal, leaving the result unattributable
  — the mistake made on 23 Nov, when two simultaneous changes took three
  measurements to untangle.
- **pub-024's dropped prose fact.** The sentence was verbatim in the prompt at
  offset 1375 of the 4500-char clip, and the instruction to use it
  ("give every reason the text offers") is already present and was not
  followed. The only lever is more prompting, which already failed here. Three
  counterexamples on the identical path (pub-010, 011, 045, all 1.00) rule out
  the prompt-dilution explanation.
- **The risk 2b citation-completion fix.** It was predicated on a 500/day
  budget that does not exist.

## 2e. The live reproduction, rehearsed at last — *24 Nov, both halves pass*

Risk 2 has carried "rehearse the live reproduction twice" as open since it was
written, and `repro.py` had never once been run against a real answer file —
which is how the `"google"` provider bug survived five tests. Rehearsed now,
on the committed pair, on a cold-started container.

**Half one — "show me this answer reproduces."**

```
$ python -m src.r2.repro questions_public.jsonl answers_public.jsonl \
      --qid r2-pub-006,r2-pub-030
connecting: local @ http://localhost graph=r2
answering with: provider=gemini model=gemini-3.1-flash-lite
submitted file was produced with: gemini/gemini-3.1-flash-lite

ok  r2-pub-006  MATCH      figures ['2024','8'] -> same, citations 18 -> 18,
                           retrieval identical (4 steps), wording 92% similar
ok  r2-pub-030  MATCH      figures ['1985'] -> same, citations 1 -> 1,
                           retrieval identical (7 steps), wording 47% similar

2 re-answered: 2 MATCH, 0 CLOSE, 0 DIFFERENT
```

Two things worth pointing at in a call. The provider line now *names what the
file was made with* and prints no disclaimer, because the provider matches —
the old code said "this is not the provider the submitted file was produced
with" every single time. And **pub-030 matched at 47% wording similarity**:
the composed sentence is model-written and came back substantially reworded,
while status, every figure, the citation set and the whole query sequence were
identical. That is the distinction the checker exists to draw, and it is also
a live demonstration that the hardened `names()` check does not fire on
rewording — a 47%-different sentence naming the same entities still matches.

**Half two — "now ask it something we just made up."**

Asked, unseen and not in either question file: *"Which nation won the most
gold medals in judo at the 2024 Summer Olympics, and how many?"*

> `not_in_corpus` — "The corpus does not contain information regarding the
> gold medal results for judo at the 2024 Summer Olympics; the only document
> provided for that event is a qualification overview." Cited: Q114270340.

Verified against the corpus afterwards: it holds judo medal events for 1988
through 2020 and, for 2024, exactly one document — `Q114270340 "Judo at the
2024 Summer Olympics – Qualification"`. The refusal is literally correct and
cites the document that proves the gap.

This is the strongest demo available, because **the plausible wrong answer is
one edition away in the same graph**. r2-pub-007 asks almost the same thing of
2020 and is answered "Japan, 9 golds" from a tally of 15 documents. A system
that pattern-matched the sport would have produced that. The trace shows it
did the honest thing instead: `coverage_check`, `events_in_sport_games`,
`medals_by_nation`, compose, then — finding nothing citable — the widening
fallback (`embed_question`, `vector_search_chunks`, `doc_for_chunk`) and a
second compose, before reporting silence. 32.3s, 9,003 input and 312 output
tokens, three model calls.

**Rehearsal two, 25 Nov — and it found the thing rehearsal one could not.**
Run on three questions chosen at random (`--sample 3 --seed 7`) rather than
the two the first rehearsal happened to pick, it reported **2 of 3 correct
reproductions as DIFFERENT**:

- `r2-pub-021` — figures `['63.5','2028','40']` against `['40']`. The re-run
  simply stopped restating "the men's 63.5 kg at the 2028 Games". Its answer,
  suspended two hours on gusts over 40 km/h, was identical.
- `r2-pub-010` — the same seven per-edition nation counts, the same most and
  the same fewest, with the closing restatement phrased once instead of twice.
  Wording similarity 19%.

Both false alarms, from comparing figures as an *ordered list*. The composed
sentence is model-written, so how much of the question it restates varies run
to run while every fact holds. **A gate that fires on two of three good
reproductions is worse than no gate**, because a judging call reads it as
"this does not reproduce" — the identical failure mode as the hardcoded
`"google"` disclaimer, reached from the opposite direction. Rehearsal one
passed only because its two questions happened to phrase themselves stably.

Fixed by judging figures as a multiset under the same
substitution-not-addition rule as `names()`. Re-rehearsed on the same three:
**2 MATCH, 1 CLOSE, 0 DIFFERENT**, and pub-010's CLOSE now also surfaces that
its query sequence moved from 5 steps to 4 — which the old verdict discarded
without mentioning.

The sequence of three rehearsals is worth keeping in view, because each one
found a different class of defect in the same tool:

| | what it found |
|---|---|
| rehearsal 1 | the tool worked, and the provider disclaimer was gone |
| rehearsal 2 | the gate was too strict: 2 of 3 good runs called DIFFERENT |
| rehearsal 3 | the fix holds on the data that broke it |

**Still open:** rehearse once more before the call, and prefer `./offline.sh`
for practice since it needs no key and no quota. Note also that Docker Desktop
on this machine has twice needed a `pkill -f com.docker` and a relaunch after
being quit — `docker info` hangs rather than failing. Start it well before the
call, not during it.

## 2f. Two efficiency fixes, measured and declined — *24 Nov*

Both were proposed as one-line changes. Measuring them is what settled it, and
in one case the measurement contradicted the first reason for refusing.

**Gating `select_source_document` on the deterministic date match.**
`src/r2/agent.py:1092` serialises the whole source catalogue into a prompt for
every `evidence` question — 2,762 input tokens a call, 9.6% of all input
tokens — even when the `by_date` match two lines above already pinned the
document. The proposal is to skip the model call when `by_date` is non-empty.

Declined, on the measurement: **only 1 of the 9 public evidence questions
carries dates in its plan at all**, so the gate would skip one model call per
50-question set, not fourteen. And that single question is exactly the case the
two-channel design exists for — a question that gives a date *and* names a
second document, where `by_date` finds the first and the model finds the
other. One call saved, on the one question where losing a document is likeliest,
on the route that already under-cites (risk 2b). Not worth it.

(My first reason for declining was that r2-pub-041 is that shape. It is not —
its plan carries no dates, so the gate would not fire on it. The measurement
is the reason; the guess was wrong.)

**Memoising `claims_by_source`.** It runs in two loops with no shared memo
(`src/r2/agent.py:1097` and `:1109`, plus a third channel at `:1312`), so any
document reached by two channels is queried twice; it is 34 of 57 duplicate
queries. Declined for now, and **not because it is risky to dedupe a
read-only query** — because `seeds` accumulates across both loops under
`if len(seeds) > 60: break`. Removing duplicate rows changes when that break
fires, which changes the evidence, which changes answers. That makes it a
semantic change needing a paid run to verify, not a free cleanup. Worth doing
with the break condition reviewed at the same time.

**What the numbers actually say, re-measured on the committed re-run.** 418
public queries, mean 8.36 per question (down from 10.60 before today's route
changes), **median 4**, 5.0% byte-identical repeats within a question. The
entire query layer costs a few seconds of the run — around 0.6% of latency. So
the redundancy is worth a fraction of a second and the real cost of the
duplication is presentational: the mean invites a question the median answers.
Fixed in `README.md` by quoting both and naming the route split, since
`evidence` is 9 of 50 questions and 52% of all queries.

## 2g. A provider outage was indistinguishable from an empty corpus — *25 Nov, honesty 10% + accuracy 40%*

A paired verification run from `ba9cee1` was spoiled, and what spoiled it was
worth more than the run.

**What happened.** Gemini returned `503 UNAVAILABLE` — *"This model is
currently experiencing high demand"* — 39 times across the pair. Retries
exhausted, so `run.py` fell to its generic exception handler, which writes a
placeholder record. That placeholder's status is `not_in_corpus`. The hidden
half took 33 of them consecutively; the public half took 7, scattered.

**Why this is the worst possible failure shape.** `not_in_corpus` is a claim
about the corpus. It was written because the *model* could not be reached, and
those two things have nothing to do with each other. The resulting hidden file
has 34 `not_in_corpus` answers out of 47 and looks finished. One of them was
r2-041, whose answer in a good run traces Martin Fourcade's medals including
the 2018 Winter Mixed relay — a question the corpus plainly answers, recorded
as a question the corpus does not contain. A judge reading that file sees a
system that is confidently wrong about two thirds of a set.

**Why the existing guard missed it.** `run.py` already stops dead on a quota
wall rather than papering over the rest of the file, and `finish.sh` says so in
a comment. But `_is_quota_error` matches `RESOURCE_EXHAUSTED` and `429`, and a
503 is neither — correctly, since a 503 *is* transient and worth retrying. The
guard was built for the failure that had already happened. One transient 503
deserves a placeholder; thirty-three in a row is an outage.

**Fixed.** A streak counter: `OUTAGE_STREAK = 3` consecutive placeholder
writes stops the run with the same contract as the quota wall — keep what
worked, name the error, say to re-run with `--resume`. `--resume` already
re-answers any record with no trace, so the placeholders are not sticky. One
isolated failure still does not lose the run, which is what kept 43 real
answers in the public half of this very run. Four tests, two on the
classifier and two driving `main()` through a stubbed agent.

**What it cost.** The day's quota, and the run. 1–14 answered, 15–47 lost to
the outage, 48 hit the real 429 at ~20:00 IST. The committed artifacts were
never overwritten — the run wrote to a scratch path — so nothing regressed.

**What is still open.** The committed hidden pair still exits 1 on `check.py`,
with six problems, all of them the 12 orphan log lines left by the r2-035 and
r2-036 503s on 24 Nov: 6 extra for r2-035, 3 for r2-036, 3 duplicate
`__bootstrap__` lines, and `431 - 12 = 419`. `check.py` itself identifies each
one as *"outside the question's own window"*. The code fix (`_prune_log`) landed
in `e78af0a` but cannot retroactively repair an artifact written before it
existed. Hand-pruning those 12 lines would make the check pass; it would also
mean the shipped log is not the log the run wrote. The artifacts should come
from one clean run instead, and the committed public pair already passes with
exit 0.

**Also fixed, found by making the mistake.** `check.py` took its two
positional arguments the wrong way round here and raised `KeyError: 'trace'`
from the middle of a comparison. It now names the mistake and exits 2, and it
no longer assumes a `trace` key exists. A traceback on the deliverable a judge
runs by hand reads as a broken system; a sentence reads as a typo.

---

## 2h. Both halves pass at last — *26 Nov, the submitted pair*

One clean paired run from `b44af87`, the first commit carrying both outage
guards. Public 10:24-11:06Z, hidden 11:06-11:37Z, scored 11:37Z.

| | public | hidden |
|---|---|---|
| `check.py` exit code | **0** | **0** |
| answers | 50/50 | 50/50 |
| status split | 45 answered, 3 not_in_corpus, 2 partial | 42 answered, 4 not_in_corpus, 4 partial |
| answers with a TigerGraph step | 50 | 50 |
| query log | 447 lines / 51 ids | 423 lines / 51 ids |
| accuracy | **93.9%**, 44/50 fully correct, **49/50 status** | key held by the judges |
| citations | recall 0.900 / precision 0.945 | — |

Graded by `gemini-3.1-flash-lite-preview` against answers written by
`gemini-3.1-flash-lite`, which `score.py` states in its own header and
`metrics.json` records as `judge_independent`.

**The outage guards earned their place on the first run after they landed.**
Three public questions failed mid-run -- r2-pub-025 and r2-pub-048 to 503
UNAVAILABLE, r2-pub-033 to **504 DEADLINE_EXCEEDED**, a fourth code this
project had not seen. They were scattered rather than consecutive, so
`OUTAGE_STREAK` correctly did *not* fire and 47 real answers survived. The
first score, with those three placeholders in the file, read 88.3% / 44 status
/ recall 0.829. `--resume` re-answered exactly those three, `_prune_log`
dropped their 14 orphan log lines, and the file went to 92.3% / 46 status /
recall 0.891 with `check.py` at 0. Without `_prune_log` that resume would have
produced the same orphaned-log failure the committed pair had been carrying
since 24 Nov.

504 was added to `finish.sh`'s keep-waiting set alongside 503. It is the same
congestion seen from the other end.

**What this costs against the previous pair.** The 24 Nov pair scored 92.5% /
47 status / recall 0.909 / precision 0.896 -- two tenths of a point and one
status better on accuracy, with higher recall and lower precision. It also
exited **1** on `check.py` for the hidden half. Trading 0.2 accuracy points for
a self-consistent deliverable 5 is the right trade: repeatability is 15% and a
judge runs that command by hand.

**The one real defect the score exposes, and it is a family.** Three questions
turn on *what the absence of a record means*, and the system gets it wrong in
both directions:

- **r2-pub-048** (0.50) — invented an official record stating the duration
  could not be established, where the key says the official status is null.
- **r2-pub-049** (0.00) — answered a question whose key is `not_in_corpus`.
- **r2-pub-050** (0.00) — said `not_in_corpus` where the key wants the answer
  that *a missing log entry does not prove the absence of the thing*.

That is one idea, missed three ways: an unrecorded event is neither a
confirmed absence nor licence to invent a record. 048 and 049 are
over-assertion, 050 is over-abstention, and all three would be addressed by
the same instruction. Worth up to ~2 points of the 40% weight and it is the
largest remaining lever on the public set. Not attempted on 26 Nov: the day's
quota went on the run and two scorings, and a prompt change to the evidence
block invalidates the pair that now passes, so it needs a full re-run behind
it rather than a patch on top of a submitted artifact.

---

## 2i. Fourth reproduction rehearsal, against the tagged pair — *26 Nov*

The first three rehearsals tested artifacts that are no longer the submission.
Three questions chosen at random from the newly tagged pair, re-answered
against the real provider:

```
3 re-answered: 0 MATCH, 3 CLOSE, 0 DIFFERENT
  r2-pub-006  answered -> answered   figures ['2024','8'] -> ['2024','8']
  r2-pub-028  not_in_corpus -> not_in_corpus   figures identical
  r2-pub-041  answered -> answered   figures [] -> []
```

Status identical on all three, figures identical on all three, no DIFFERENT.
The provider line reads `gemini/gemini-3.1-flash-lite` on both sides, which is
the line that silently disclaimed every reproduction before `repro.py` was
fixed to read it from the record.

CLOSE rather than MATCH on all three because retrieval moved (4->5, 9->7,
16->12 steps) and r2-pub-006's citation set went 18 -> 8. Retrieval moving is
the model choosing what to retrieve, which is the one decision it is supposed
to own; the gate is right to report it and right not to call it a failure.

**One thing checked rather than assumed.** r2-pub-006 answers "Japan, 8" to a
*which nation won the most, and how many* question, and losing 10 of 18
citations on a re-run looked like it might mean the model was doing the
counting. It is not. The record carries a code-computed block reading `gold
medals by nation, wrestling at 2024 Summer | unit: gold | highest: 8 ['JPN']`,
and the answer is that argmax read back. `computed` is present on 33 of 50
public answers and 30 of 50 hidden ones. The 18 citations are the documents the
count ran over, which is exactly the gate's computed-citation rule; the
re-run's 8 is the less complete set, not the better one.

Worth recording because the first two attempts to check this looked at the
wrong field (`tallies`, which does not exist — the field is `computed`) and
then at the wrong block of six (`nations per event`, a different axis from the
question). Both near-misses would have been reported as a central design rule
failing.

---

## 2j. The one question whose failure is retrieval, not judgement — *26 Nov, unmeasured*

> **Corrected on 30 Nov — see 2w.** This was wrong, and so was 2u where it
> repeated the claim. r2-pub-044 cited `SYN-LA28-S030`, which carries the
> July 1 date in its publication line as `2028-07-01`; the grep behind this
> section searched for `"july 1"` and missed it. No public question fails on
> retrieval.

Of the six public questions that lost points, `r2-pub-050` is the only one
whose answer is a sentence the corpus states outright.

> **Q.** Does the absence of a central operations-log entry prove that no
> equipment pause happened?
> **Key.** No. It means no verified entry exists; the event may or may not
> have had a pause. Both witness estimates remain unverified.
> **Ours.** `not_in_corpus` — "the provided documents do not address the
> evidential value of such absences".

`SYN-LA28-S028` ends: *"The check could neither confirm nor rule out a
pause."* We hold the answer and said we did not.

**The trace says why.** The plan came back `{"route": "evidence",
"wants_evidence": true}` and nothing else — no entities, no sport, no event
phrase, because the question names no athlete, sport, year or event. The
evidence route's lexical pass searches `plan.entities + event_phrase +
athlete + person`, so with an empty plan it searched nothing. Its own
docstring describes the capability that would have saved this question — *"a
search for 'equipment pause' finds the operations log that a search for the
athlete does not"* — and the plumbing to reach it was missing.

That leaves the source-catalogue selection as the only channel, and it
returned exactly one record: `SYN-LA28-S038`, the triathlon race director's
log, whose Source line reads *"signed operations log"*. Two of the 39 records
answer to "an operations log"; the question's other term, *equipment pause*,
appears in only one of them, and that is the one not chosen. The heading match
beat the body match.

**What was rejected, and why.** The obvious fix is to search on the question's
own words. The README and risk 8 both advertise that *no Round 2 code reads
the wording of a question*, and the judges "will check the code". Spending a
documented Rule 4 property — rated *could be fatal* — on one public point is a
bad trade, so no code was added that reads question text.

**What was done instead.** `_select` gained a `guidance` argument, passed at
exactly one of its six call sites: the source catalogue, reached only by the
evidence route. It tells the selector to judge a record by its whole text
rather than by how many of the question's words land in its title or Source
line, and to return every record that could bear on the question rather than
only the closest. The model still does all the interpreting; the code still
only uses keys the graph handed it. A test asserts the other five catalogues'
prompts are byte-identical, and another asserts the guidance names no
question, document id or gold value.

**Why the risk is lower than it looks**, which the existing traces settle for
free:

| question | score | source records selected |
|---|---|---|
| 039, 040, 043, 044, 047 | 1.0 | 11, 11, 20, 6, 18 |
| 022 | 1.0 | 0 |
| 041 | 0.5 | 5 |
| 049 | 0.0 | 15, including the right one |
| **050** | **0.0** | **1, and it is the wrong one** |

Every evidence question that scores full marks already selects a broad set,
and the one that fails is the only one that returned a single record. The
guidance asks for the behaviour the working cases already have; it is not a
new behaviour imposed on them.

**Scope, honestly.** This can only fix 050. `r2-pub-049` already retrieved
`SYN-LA28-S028` and still scored 0.0, because its failure is a status
judgement — the key declines a question that presupposes an officially
confirmed stoppage, and we answered it correctly on the facts with the wrong
status. `r2-pub-048`'s loss is the same family: our answer opens by asserting
the stoppage *occurred*, where the only official check "could neither confirm
nor rule out" it. Both want a rule about asserting an occurrence that no
record confirms, which is a composer change with a blast radius across all 100
questions. Not attempted without the quota to measure it.

**Status: unmeasured, and parked off `main`.** Today's quota went on the
submitted pair, two scorings, the resume and the rehearsal; the probe for this
change returned `429` after writing zero answers, which is the outage guard
behaving correctly.

It now lives on the branch `source-pick-guidance` and **not on `main`**,
because leaving it on `main` broke something worth more than the point it
might win. `r2-submission` is two commits behind `main`, so `main` carried a
38-line change to `agent.py` while still carrying the answer files produced
*without* it. A judge who clones `main` rather than the tag, re-runs, and gets
different answers than the committed ones is looking at a repeatability
failure — 15% of the score — caused entirely by an unmeasured change kept in
the wrong place. `main`'s `agent.py` and test suite are now byte-identical to
the tag's, verified by `git diff r2-submission -- src/r2/agent.py
tests/test_r2.py` returning nothing. This document and
`measure_evidence.sh` stay, because neither can change an answer.

The quota may not come back in time. 29 Nov is the submission day rather than
a working day, and 27 and 28 are not certain, so the tagged pair is the
submission unless a measurement clearly beats it. Merging the branch is
therefore gated on completing *both* stages — the 9-question gate and a full
paired re-run — in one day. A half-finished promotion is worse than no
promotion. A local-model probe of the selector returned nothing either way, so
qwen3:8b cannot stand in for this. `./measure_evidence.sh` runs stage one when
the quota resets: the 9 evidence questions and their scores against the
baseline 6.5/9, written to a scratch path that cannot touch the tagged
artifacts. A full paired run follows only if that improves. If it does not, the
change is reverted and `r2-submission` stands as tagged.

---

## 2k. The hidden set's partials, audited by hand — *26 Nov, one real bug found*

The hidden half ships with no answer key, so the only checks it gets are the
audit, `check.py`, and reading it. Eight of its 50 answers are `partial`. All
eight read, with the corpus checked behind each claim:

**Three are correctly partial** — the list shape that scored full marks on the
public set: give every edition the corpus has and name the ones it does not.
The claimed absences were verified against the corpus rather than taken on
trust, and all four are real: no men's 100 metres 2020 (r2-022), no women's
high jump 2020 (r2-013), no women's slalom 2018 or 2022 (r2-034). Nothing to
fix.

**Two are the authority questions working as designed.** r2-012 refuses to let
a July 17 headline establish a barring the shooting jury's final decision
contradicts, and r2-021 reports what can be said about a 9,000-metre split
"without presenting an estimate as a measurement" — naming the official record
as unverified and the coaching memo's 23:43.10 as provisional. These are the
two best answers in the file.

**One is a genuine gap.** r2-015 names Jim Hunt as the governor who both
preceded and succeeded James G. Martin, then says the corpus does not state
his total years in office. `computed` is empty. If the corpus carries his
terms, that total is arithmetic the code should be doing.

**And two were a real bug, now fixed on a branch.** r2-018 and r2-019 ask which
nation won the most long-track speed skating golds and the most biathlon events
at the **2026 Winter** Games. Their traces:

```
events_in_sport_games {"sport_key": "biathlon", "games_year": 2026, "season": "Summer"}
medals_by_nation      {"sport_key": "biathlon", "games_year": 2026, "season": "Summer"}
```

Six query sites and four tally labels fell back to `"Summer"` whenever the
planner left the season blank, and neither plan carried a season at all. The
queries matched nothing, `medals_by_nation` had nothing to tally, `computed`
came back empty, and the composer counted the medals itself out of the article
prose — "France won the most biathlon events, with 3", an argmax asserted by
the model. **Code doing every count, argmax and tie is the rule this system is
built on, and on these two questions it silently did none of them.**

No prompt change would have helped, because the planner emitted no season to
correct. The Games catalogue already knew: a year maps to exactly one season
for 19 of the 21 years in this corpus, and only 1988 and 1992 carry both, from
before the cycles were offset. `_season_for` now takes the planner's season
when there is one, otherwise asks `self.games`, and guesses only when the year
is ambiguous, absent, or outside the corpus. It reads graph rows and
model-emitted years, never the question.

Measured blast radius, against the committed artifacts rather than argued:
**zero public questions and exactly two hidden ones** sent a Winter year as
Summer. The fix is a no-op on every Summer question by construction, so the
92.3% public measurement stays a measurement of this code — and a test asserts
that against `answers_public.jsonl` directly, checking that every
`(games_year, season)` pair the submitted run sent comes back identical from
the lookup. That test caught its own first version modelling reality wrongly:
the `games_year: 0` coverage checks take their season from the plan, and it now
asserts that rather than skipping them.

On branch `season-from-graph`, not `main`. Promoting it costs ~125 calls to
re-run the hidden set plus a spot-check of the public `sport_games` questions
— cheaper than the full pair a prompt change forces, because the public path
provably does not move.

---

## 3. The build fails on the judges' machine — *up to 15%*

**Cost:** repeatability is graded on "clean setup, locked dependencies" and a
judge may run `./build.sh` live.

**Evidence, found by testing rather than assuming:**
- The full repository lock carries Round 1's `igraph` and `leidenalg`, which
  build from source. Round 2 imports neither.
- A fresh venv on this machine's default `python3` (3.9) fails deep in
  dependency resolution complaining about `aiohappyeyeballs`, a transitive
  dependency of the Google client that requires 3.10+. Nothing in the repo
  stated a Python version.

**Done, and verified:** `requirements-r2.txt` is the transitive closure of
what the Round 2 path actually imports (84 packages), confirmed to resolve on
a clean 3.12 with no C extensions. `build.sh` checks for 3.10+, reports what
it found, and says how to point at a newer interpreter. `.python-version`
records 3.12.

> **Correction, 2 Dec — "verified" was the wrong word, and this section was
> wrong in three places.** What had been verified was that
> `requirements-r2.txt` *resolves*. Nobody had run `./build.sh`. Running it
> from a fresh clone on 2 Dec: it exited 1 on this machine's `python3` 3.9
> (the check works; the command still fails, with `python3.12` on the PATH all
> along); a first build installed **none** of the 32 GSQL queries, because
> `load.py` installs them only in its `--skip-schema` branch and `build.sh`
> always took the other one; a second build died on `ADD VERTEX Document`; and
> the closure was missing `tiktoken`, so the chunk step — the entire text layer
> — failed on every clean install. The closure is 85 packages, not 84. All
> fixed in `build.sh` and `requirements-r2.txt`, gated by test 115, and written
> up in **2af** with the end-to-end verification. Nothing in `src/` changed.

## 4. Trace, log and metrics inconsistency — *up to 15%*

**Cost:** the judges recompute every number in `metrics.json` from the answer
files and say a mismatch counts against repeatability.

**Evidence:** `Trace.generate` read the usage object as a dict, but
`llm.generate` returns a dataclass. **Every token count in both submitted
files would have been 0**, failing the brief's own "tokens add up" check on
all 100 lines. Found only because a run was inspected rather than trusted.

**Done:** fixed; `metrics.json` is derived from the answer files alone, so a
mismatch is impossible rather than unlikely; each record carries
`started_at`/`finished_at` so log timestamps can be matched to it; and
`src/r2/check.py` gates the whole submission — every trace against the
brief's constraints, one real answer per question, every TigerGraph step
matched to a log line, every log line inside its own question's window. It
exits non-zero, so it can be believed.

## 5. Over-abstention: false `not_in_corpus` — *accuracy 40% + honesty 10%*

**Cost:** scores 0 on a question the corpus *does* answer, and reads as
evasion rather than honesty.

**Evidence:** the dominant failure in the first measured run — 10 of 15
imperfect answers were false `not_in_corpus`, and **every one was our defect,
not the model's caution**: an unlabelled medal tally the composer rightly
refused to read as a gold tally, a director column that was never returned, a
country name truncated to `JAP`, a grounding rule that read `10 m` and
`10 metre` as different events.

**Done:** all seven defects fixed; each affected question retested
individually and 12 of 15 now answer correctly.

**Corrected 22 Nov:** the 40/50 figure was wrong. It counted 25 placeholder
records, written before `run.py` learned to stop dead on a quota error, as
wrong statuses. Measured against the public set's own `status` field on the 25
real answers, status was **25 of 25 correct**. Over-abstention is therefore not
the demonstrated problem it was recorded as -- but it is also untested, because
all six public questions that are not plain `answered` (four `not_in_corpus`,
two `partial`) fall in the half that has not been run.

Two of those four `not_in_corpus` questions carry **gold documents**
(r2-pub-046, r2-pub-049): the correct answer cites the documents that establish
the gap. The composer is now told so explicitly, and the audit no longer treats
`not_in_corpus` with citations as a defect -- a check that would have pushed the
system toward citing nothing on the questions where citations are worth most.

**Open:** re-measure on a complete run. The number to watch is `status_correct`,
which was 40/50.

## 6. Citations that do not support the answer — *10%*

**Cost:** a tenth of the score, and the easiest to lose silently.

**Evidence, measured on the 25 completed answers:** recall **0.968**,
precision **0.953** (up from 0.779 before the fixes). Two outliers in opposite
directions: a count question cited all 18 event documents where the key cites
the 8 that were counted (precision 0.44), and a "which film" question cited
only the winner where the key cites all five candidates compared (recall 0.20).

**Done:** the composer is now told to cite what a reader would have to check —
for a count, the records counted; for a "which one of these", the candidates
compared; for a single fact, the document stating it — and that citing
everything in the evidence block is as wrong as citing too little.

**Open:** re-measure. The gate already drops any citation absent from the
retrieved evidence, so the failure mode left is over- or under-citing real
documents.

## 7. Hidden-set question families handled worse than the public ones — *40%*

**Partly closed 22 Nov:** the hidden set now gets two checks that need no gold
answers and no quota. `python -m src.r2.audit` holds each answer against the
arithmetic its own record carries and prints a worklist worst-first — a figure
the query never computed, a tie reported as one holder, a status contradicting
its own text, a route whose queries all returned nothing. `python -m
src.r2.smoke` proves all ten route cases still return evidence from the graph
before a run is paid for; it caught `event_series` returning 758 rows and
citing none of them. Neither replaces reading the answers, and the three
filters below still apply.


**Cost:** the hidden set is what is actually scored, and we cannot measure
against it.

**Evidence:** families visible in the hidden questions that the public 50
exercise only lightly — a team result where the medal line names a whole squad
(men's ice hockey), ratio arithmetic (gross ÷ budget), an as-of date, "the
Games immediately before/after", and a total-years-served calculation across
two office blocks in different articles.

**Open and the plan:** after the hidden run, review **every** `not_in_corpus`,
every answer with no citations, and every answer whose route looks wrong for
the question. Those three filters catch a family failing without needing a
key. The layer probe already showed all 30 public families reachable from the
parsed records, so a failure here is an agent problem, not a data one.

## 8. Rule 4 — question-specific rules in the repository — *judgement call, could be fatal*

**Cost:** the judges "will check the code." Being *suspected* of tuning is
nearly as bad as doing it.

**Evidence:** two places in this repository pattern-match on question text.
Both are Round 1: `src/pipelines/jev_planner` and `src/pipelines/event_graph`.
`scripts/r2_layer_check.py` hard-codes question parameters deliberately, as a
development probe.

**Done:** no code in the Round 2 answering path reads the wording of a
question — the model interprets it and may only emit keys the graph just
handed it. Both Round 1 files carry a header saying they are not in the Round
2 path, the probe says so in its first line, and **the README names all three
itself** rather than leaving them to be discovered by grep.

**Residual:** low, and accepted. Deleting them would erase a reproducible
Round 1 result.

## 9. Efficiency figures that look bad, or dishonest — *10%*

**Cost:** a tenth of the score, and a cost figure that cannot be audited is
worse than a high one.

**Evidence:** 2.6 model calls and ~5.2k tokens per question, median latency
16s. But the latency includes **rate-limit pacing**: calls are spaced to stay
under the per-minute cap and that sleep happens inside the call, so roughly
`4.5s × (calls − 1)` per question is waiting, not work.

**Done:** the README states the pacing and the arithmetic to subtract it, from
numbers already in `metrics.json`. Each trace step now records which provider
served it, and `cost_usd` prices only tokens actually billed — charging a free
call at a paid rate would have overstated cost roughly threefold.

**Also available, tested, not enabled:** `SMALL_CALL_PROVIDER` moves planning
and selection to a second provider. The planner prompt is ~1.3k tokens and a
selection 0.4–2.8k, while the answer prompt reaches 11k — and Groq's free tier
allows 1,000 requests a day but caps a request at 8,000 tokens per minute and
**rejects anything larger outright rather than throttling**. So every stage
except the answer fits there. Verified: the planner produces the correct plan
on Groq, and two questions ran end-to-end on it before a third exceeded the
window exactly as predicted. Left off by default because the submitted runs
should use one validated configuration, and accuracy at 40% outranks
efficiency at 10%.

## 10. Answer formatting that loses partial credit — *40%, at the margin*

**Cost:** scoring is fact by fact. A complete list buried in prose, or a
number without the thing it counts, loses marks the system has earned.

**Evidence:** the judge marked two answers down for incompleteness rather than
error — a missing reallocation after a disqualification, and one of several
reasons given in an article.

**Done:** the composer is told to give every item for a list and nothing else,
to state what a count counted, to give the consequence as well as the cause,
and to give every reason the text offers rather than the first.

**Residual:** real but small, and only measurable through the next score.

### 2l. The gate that stopped a change (27 Nov)

`source-pick-guidance` was built on 26 Nov because r2-pub-050's selector
picked `SYN-LA28-S038`, a triathlon race director's log whose Source line says
"signed operations log", over `SYN-LA28-S028`, the archery incident check whose
body is the only place an equipment pause is mentioned. Heading match beat body
match. The branch passed a guidance string to the source catalogue's `_select`
call telling it to judge a record by its text.

It was deliberately not merged without measurement. `./measure_evidence.sh`
re-answered the 9 public evidence questions on 27 Nov, against a baseline of
6.5 of 9 from the tagged pair.

| | baseline | after |
|---|---|---|
| r2-pub-022 039 040 043 044 | 1.0 each | 1.0 each |
| r2-pub-041 | 0.5 | 0.5 |
| r2-pub-047 | 1.0 | **0.8** |
| r2-pub-049 | 0.0 | **1.0** |
| r2-pub-050 | 0.0 | 0.0 |
| **total** | **6.5** | **7.3** |

The total improved and the change was **still rejected**, because the trace
says why it improved and it was not the change. r2-pub-050 selected
`SYN-LA28-S038` again — byte for byte the same wrong record, so on the only
question the guidance was built to fix it is a measured no-op. What moved was
r2-pub-049, whose status flipped from `answered` to `not_in_corpus` over
retrieval that differs in one of 22 selections, and r2-pub-047, which lost 0.2
for not mentioning a certificate. Both are composer nondeterminism on
unchanged retrieval. +0.8 of noise, 0.0 of effect.

Merging it would have bought nothing and cost the thing that matters more: with
an inert change in the run, a regression anywhere in the pair could no longer
be attributed. The branch stays unmerged and the finding is the deliverable —
a plausible fix, built on a correct diagnosis, that does not do what it was
designed to do. The gate cost ~35 calls and was worth every one.

What it also shows: r2-pub-049's gold status is `not_in_corpus`, and the system
reaches it or misses it on a coin flip. That is the 048/049 calibration gap in
risk 2j, now with a second observation. It is a composer change with a blast
radius across all 100 questions and it was not attempted on a day with one run
left in it.

### 2m. Where the 3.84 lost points actually are (27 Nov)

The public score file was read question by question rather than in aggregate,
which it should have been a week ago. 92.3% is 3.84 points lost over 6 of 50
questions, and **four of the six are one defect**:

| qid | key says | we said | direction |
|---|---|---|---|
| r2-pub-049 | `not_in_corpus` | answered | **over**-claims |
| r2-pub-048 | `partial`, status null | answered, having *invented* an official record saying the duration could not be verified | **over**-claims |
| r2-pub-050 | answered | `not_in_corpus` | **under**-claims |
| r2-pub-042 | answered | partial -- "no evidence" that Long Beach Arena was the planned venue, which the corpus documents | **under**-claims |

That is 2.0 of the 3.84, or 52% of all public point loss, from a single root
cause. The remaining 1.84 is incompleteness: r2-pub-041 missing three facts it
had retrieved, and r2-pub-024 missing one of three.

**The important part is that the four fail in opposite directions.** This kills
the obvious fix. Any instruction that makes the composer more willing to answer
recovers 050 and 042 and loses 049 and 048; any instruction that makes it more
cautious does the reverse. A nudge cannot work here, and a nudge is what would
have been written without this table -- risk 2j proposed exactly that and it
would have been a wash at best.

The actual defect is structural: **the composer decides its status from its own
confidence, when the graph has already answered the question it should be
deciding from.** `coverage_check` asks the corpus whether a document matching
what the plan pinned down exists at all, and zero matches is the evidence that
separates "the corpus does not record this" from "I am not sure". That signal
exists, is called, and does not bind the status. r2-pub-048 is the sharpest
illustration: the system did not merely guess wrong, it *invented an official
record* stating the duration could not be verified, in order to justify a
status. An invented record is the worst failure available to a submission
graded 10% on honesty, and it happened in service of calibration.

**Not attempted, deliberately.** Binding status to coverage evidence changes
the composer for all 100 questions, 44 of which are currently fully correct. On
27 Nov there was one run left in the day's quota and no second run to recover
from a regression; the expected value of a 2-point fix that can move 44 correct
answers is not positive without a day to measure it on. The same discipline
that rejected the two changes in 2l applies here, and more strongly, because
this one cannot be gated on a handful of questions -- its blast radius *is* the
whole set.

**Correction, 27 Nov, later the same day: the fix named above is a no-op, and
2p has the one that works.** The claim was that binding status to
`coverage_check` evidence would fix this. It would not. Replaying the rule over
all 100 committed answers -- every `coverage_check` step records its row count
in the trace, so this costs no quota at all -- the number of answers where
every `coverage_check` returned zero rows *and* we answered or partialled is
**zero, in both halves**. The rule would never once have fired. Had this been
shipped on the strength of the paragraph above, it would have consumed a full
quota day and changed nothing.

The paragraph was wrong in a specific and instructive way: it identified a real
signal, assumed without checking that the signal discriminated the failing
cases, and then wrote a convincing argument on top of the assumption. The cost
of checking was one script over files already on disk.

**What to say if a judge asks what we would do next.** 2p, and this correction
alongside it. The pair is a better answer than either: the loss was measured
per question, the first root cause named was plausible and wrong, the check
that falsified it was free and was run before any quota was spent, and the
cause it led to instead was a contradiction in our own prompt.

### 2n. A correct answer that the arithmetic block would have made wrong (27 Nov)

`audit` flagged hidden r2-027 on the re-run, as it had on the tagged run:

```
FIGURE NOT IN THE ARITHMETIC: ['6.41'] appear in the answer but not among
  the figures the query computed
SUPERLATIVE NOT TAKEN FROM THE ARITHMETIC: the plan asked for the most, the
  ranking puts ['El Mariachi'] at 276.817 in 'gross divided by budget, films
  where both figures are stated in the same currency', and the answer names
  neither that holder nor that figure
```

The question asks which Ron Howard film earned most relative to its budget.
The answer -- The Da Vinci Code, ratio 6.41 -- **is correct**. Checked directly
against the graph: `films_by_director` with `director_key='ron howard'` returns
7 films, all with budget and gross stated in USD, and their ratios are 2.3,
2.85, 6.3, 3.81, 5.46, **6.41** and 6.35. 6.41 is The Da Vinci Code
(budget 125,000,000, gross 801,300,000) and it is the maximum.

**The answer is right because the composer ignored the arithmetic it was given.**
The trace shows `films_by_director` called twice and then
`films_with_figures {"currency": ""}`, which returns every film in the corpus.
The ratio tally was built from that second result, so it has 478 entries and
ranks El Mariachi first at 276.817 -- a film Ron Howard did not direct. Had the
composer obeyed the block headed ARITHMETIC ALREADY DONE FOR YOU, which it is
told is authoritative, it would have answered "El Mariachi".

So the arithmetic rule -- the one commitment this whole system rests on -- was
pointed at the wrong population on this question, and the only reason the
answer is right is that the model did the division itself and got it right.
That is luck, and it is the inverse of the usual failure: not a model
overriding correct code, but a model rescuing incorrect code.

**Not fixed, and the reason is measured.** Three questions call
`films_by_director`: r2-pub-005, r2-pub-017 and r2-027. Both public ones score
1.0 and r2-027 is already correct, so restricting the tally to the pinned
director's films has **no accuracy upside at all** -- its only gain is that
`computed` would then contain the ranking the answer actually used. Against
that, 2l measured what happens when the figures in front of a composer change:
correct arithmetic added to the office route turned a correct answer wrong.
Changing the population of a tally on a day with no second run, for zero
expected points, is the trade that discipline exists to refuse.

It is written down instead, because it is a **latent** fault rather than a
current error, and a latent fault that the audit catches on every run is in
better shape than one nobody has looked at. If the composer ever starts
trusting the block as instructed, this question starts failing.

### 2o. The hidden set re-run on the promoted fix (27 Nov)

The season fix was merged and the hidden set re-run on it -- the hidden set
only, not the pair, and that choice is the point.

A full paired re-run costs ~300 calls and would have re-rolled the public
accuracy. The season fix provably cannot change a public answer
(`test_the_fix_changes_no_season_already_in_the_committed_public_traces`
asserts every (games_year, season) pair in the committed public traces comes
back identical), so re-running the public half could only have introduced
composer nondeterminism into a measured 92.3% on the last available run day.
The 9-question gate in 2l had just measured that nondeterminism directly: 2 of
9 answers moved on unchanged retrieval. Extrapolated over 50 questions that is
a coin flip on several points, taken for tidiness rather than for score.

| | tagged run | re-run |
|---|---|---|
| answers | 50/50 | 50/50 |
| `check.py` | exit 0 | **exit 0** |
| answered / n-i-c / partial | 38 / 4 / 8 | **40 / 5 / 5** |
| citations | 198 | **212** |
| answers with no TigerGraph step | 0 | 0 |
| answered-or-partial with no citation | 0 | 0 |
| answers with empty `computed` | 20 | **18** |

Four answers changed, and each was read against the corpus rather than counted:

- **r2-018** partial to answered. Speed skating at 2026 now queried as Winter;
  `computed` went from empty to 6 blocks; the answer is NED with 5 golds, taken
  from `gold medals by nation ... highest 5 ['NED']`.
- **r2-019** partial to answered. Biathlon at 2026 likewise. The previous run
  said "France won the most biathlon events, with 3" -- a figure the model
  counted out of prose because the Summer query had matched nothing. It now
  says FRA with 6, from `gold medals by nation ... highest 6 ['FRA']`. The
  figure was wrong *and* model-asserted; it is now right *and* code-computed.
  This question alone is why the fix was worth a run.
- **r2-012** partial to answered, and nothing to do with the season fix. The
  previous answer described the jury decision without answering the question;
  the new one answers "No." and then cites the same two records. Better, and
  it is nondeterminism rather than a change we made.
- **r2-028** answered to `not_in_corpus`, which looked like the one regression
  and is not. The previous answer said "48 athletes took part in the men's 400
  metres at the 2024 Summer Olympics". The event vertex has
  `competitors: -1` -- the corpus's "not stated" marker -- and the 48 comes
  from a prose sentence about how many *qualified*. The new answer gives the 48
  and says the corpus does not state participation, which is the honest reading
  of a field that is explicitly absent.

Three improvements, one correction, no regression, both halves still exit 0.

### 2p. The calibration defect, found and measured (27 Nov)

2m established that four of the six public questions that lose points are
calibration failures worth 2.0 points, failing in both directions. It then
named the wrong cause. The right one is not in the retrieval at all. It is in
`COMPOSER_SYSTEM`, and it is a contradiction between two passages four lines
apart.

The `partial` clause said:

> partial ... **This includes the case where the corpus records rival claims
> but confirms none of them**: the claims are an answer to what the sources
> say, and the unconfirmed value is the missing part.

The fourth of the four shapes said:

> **Unverified is not confirmed.** Asked for a confirmed, official or
> established value, figures that the sources themselves mark as unverified
> cross nothing off -> **not_in_corpus**.

Same situation, opposite statuses, one prompt. The key agrees with the first:
r2-pub-048's key is `partial` and r2-pub-050's is `answered`. No keyed question
in the public set supports the second. A model handed both rules will pick
one per question, which is exactly the both-directions failure 2m measured and
could not explain.

**The blast radius was measured before anything was changed, and it is small.**
Of the eight answers across both halves that come back `not_in_corpus` and are
either keyed correct or unkeyed, every one is plain absence -- "the corpus does
not contain the box-office gross for Cocoon" -- and not one leans on the
fourth shape. Only five answers in either half invoke unverified-style
reasoning at all, and on the public side all three of those already score 0.5
or worse. So removing the contradiction risked at most 1.0 point and stood to
recover 3.0. That is the opposite of the 100-question exposure 2m assumed, and
it is why this was affordable to gate on a day with 175 calls left.

**The gate: 4 targets, 3 controls, 24 calls.**

| qid | role | before | after |
|---|---|---|---|
| r2-pub-028 | control -- plain absence | 1.00 | 1.00 |
| r2-pub-046 | control -- a count is not a name | 1.00 | 1.00 |
| r2-pub-041 | at risk | 0.50 | 0.60 |
| r2-pub-042 | target | 0.50 | **1.00** |
| r2-pub-048 | target | 0.50 | 0.50 |
| r2-pub-049 | target | 0.00 | 0.00 |
| r2-pub-050 | target | 0.00 | **1.00** |
| | | 3.50 | **5.10** |

+1.60 with no regression on any of the seven. Both fixes are by the intended
mechanism rather than by luck: r2-pub-042 had asserted there was "no evidence"
that Long Beach Arena was the planned venue and now names it, and r2-pub-050
had declined a question whose whole subject is whether a missing log entry
proves anything, and now answers it -- "No, the absence of an entry in the
central operations log does not prove..." -- which is what its key asks for.
On a 50-question set, +1.60 is +3.2 points of accuracy, 92.3% to about 95.5%.

**Two further refinements were written and both measured worse.** This is the
part worth reading.

| version | the idea | total on 6 | regressions |
|---|---|---|---|
| remove the contradiction | 1 edit | **+1.50** | none |
| split value vs judgement | the key distinguishes a request for a confirmed *value* from a request for a *judgement* about the evidence | +1.00 | none |
| add a supersession rule | a superseded record still truthfully states what it stated | +0.50 | r2-pub-046, 1.00 -> **0.00** |

Both refinements are defensible on paper, and the second one did exactly what
it was written to do -- it fixed r2-pub-042 by getting the composer to treat a
provisional venue allocation as the original plan it plainly is. It also broke
a control that had nothing to do with it. The simplest version of the fix is
the one that measures best, and the only reason that is known is that the
controls were in the gate from the start. Had the gate contained the four
targets alone, the worst of the three versions would have looked like the best.

**Why it is not in the submission.** Using it means re-running both halves from
one code version: 241 answering calls plus 50 for the judge. Roughly 175
remained in the 27 Nov pool after the gate. A public-only re-run is not an
option -- it would leave the two halves produced by different code, so a judge
re-running the repository would reproduce neither, and the 15% repeatability
claim would be false. The fix is committed on `calibration-evidential-state`
with its gate numbers in the commit message, and `scripts/promote-calibration.sh`
runs the whole promotion as one command.

**The honest caveat.** +1.60 is seven questions, four of them chosen because
they were failing. The three rules the fix rests on generalise -- a corpus
holding a dispute is not a silent corpus, a missing record is not proof of
absence, and an invented official record is worse than an admitted gap -- but
the measurement does not prove they generalise. The controls held and no
question regressed, which is the most that 24 calls can establish.

### 2q. The calibration fix, promoted and measured on both halves (28 Nov)

2p gated the fix at +1.60 over seven questions and held it back because
promotion needs both halves from one code version. 28 Nov opened a fresh
500-call pool, so it was run: 50 public, 50 hidden, judge over the public set,
roughly 293 calls.

| | banked (27 Nov) | promoted (28 Nov) |
|---|---|---|
| public accuracy | 92.3% | **93.9%** |
| fully correct | 44/50 | 44/50 |
| **status correct** | 46/50 | **49/50** |
| citation recall | 0.891 | **0.900** |
| citation precision | 0.914 | **0.945** |
| questions scoring zero | r2-pub-049, r2-pub-050 | **r2-pub-049 only** |
| hidden citations | 212 | **224** |

Every aggregate the brief grades moved the right way, and the one that matters
most for what this fix was built to do is **status correct, 46 to 49**. The
calibration defect of 2m is substantially closed: of the four questions it
named, r2-pub-042 and r2-pub-050 are now fully correct and r2-pub-041 improved,
leaving r2-pub-049 as the single remaining zero in the public set.

**What the re-run cost, stated in full.** Five public answers moved and two of
them moved down:

| qid | | why |
|---|---|---|
| r2-pub-050 | 0.00 -> **1.00** | now answers what a missing log entry proves |
| r2-pub-042 | 0.50 -> **1.00** | now names the planned venue it had denied |
| r2-pub-041 | 0.50 -> **0.80** | more of the key's facts given |
| r2-pub-044 | 1.00 -> 0.50 | omitted the July 1 allocation date; status and citations still perfect |
| r2-pub-047 | 1.00 -> 0.50 | attributed a count to an "LA28 shooting jury" the key does not support, and cited 2 of 4 instead of 3 of 4 |

Two hidden answers also changed status, and both look worse to us than what
they replaced, though the hidden key is held by the judges so this is our
reading and not a score:

- **r2-013** held five of six requested editions and said so, `partial`. It now
  gives the five and calls itself `answered`, while its own explanation still
  notes the 2020 Games are absent. A question naming six editions asks for six
  values; this is the first of the four shapes, and it is the shape the answer
  no longer obeys.
- **r2-028** said the corpus does not state how many athletes took part and
  that 48 is the number who *qualified*. It now says 48 competed, while its own
  explanation still says "were able to qualify". Whether that costs anything
  depends on a key we cannot see -- the published article does say 48 -- but an
  answer contradicting its own explanation is not something to be comfortable
  about.

**Are those four regressions caused by the fix? Three of them, no.** The edit
governs one situation: rival claims that nothing confirms. r2-pub-044 is an
omitted date, r2-013 is a missing edition, and r2-028 is the difference between
qualifying and competing. None involves a rival claim, and none goes through
the passage that changed. They are the re-run's nondeterminism, which the 27
Nov rehearsal measured at roughly one status flip in nine on byte-identical
retrieval and which lands on any re-run whatever the code says. r2-pub-047 is
the one that plausibly is ours: the fix tells the composer to say who claimed
what, and on that question it named a source the key does not support.

**So the nondeterminism tax is now measured on 100 questions rather than 9.**
Seven answers moved across both halves on a re-run whose code change can touch
only a handful: three up, four down or sideways. That is the number to quote
when asked how repeatable this is -- not as an excuse, but because it is the
honest denominator for every before-and-after table in this file, including the
one above. The +1.6 points is net of it.

**Why it was promoted anyway.** On the half where a key exists, accuracy, status
correctness, citation recall and citation precision all improved, and the
number of questions scoring zero halved. The concerns on the hidden half are
inferences about an unseen key, and one of the two may well favour the new
answer. Reverting would trade four measured improvements for two guesses.

**What was not possible.** Fixing r2-pub-047 or the two hidden flips means
another both-halves run at ~291 calls, against roughly 207 left in the 28 Nov
pool. There is no second run today, and 29 Nov is the submission date rather
than a working day. This run is the submission.

### 2r. Where the nondeterminism actually comes from -- temperature was not it (28 Nov)

2q measured a "nondeterminism tax": seven answers moved across the 28 Nov
re-run although the code change could touch a handful, and four of those moves
cost points. The obvious cause was sampling temperature, and a grep found
something that looked damning: **`src/common/llm.py` never set a temperature at
all**, so every call in both rounds ran at the provider default of 1.0 --
sampling from the distribution on a task that has one right answer.

That is a real finding and the inference from it was wrong. Setting
`temperature=0` and running the same five questions twice, same inputs, same
code:

| qid | run A | run B | |
|---|---|---|---|
| r2-pub-028 | `not_in_corpus` | `not_in_corpus` | citations differ |
| r2-pub-046 | `not_in_corpus` | **`partial`** | **status flipped** |
| r2-pub-048 | `not_in_corpus` | **`answered`** | **status flipped** |
| r2-pub-049 | `not_in_corpus` | `not_in_corpus` | citations differ |
| r2-pub-050 | `answered` | `answered` | identical |

**One of five byte-identical, and two statuses flipped between consecutive
runs at temperature 0.** The hypothesis is falsified, and the change was
reverted rather than shipped.

**Why it fails, and why the answer matters more than the fix would have.**
Answering a question here is not one model call, it is a cascade: the planner
chooses a route, a route issues graph queries, some routes call the model again
to select a source document, and the composer sees whatever that produced.
Greedy decoding at the last step does nothing about a different choice at the
first, and a different choice at the first yields *different evidence*. The
nondeterminism is in what gets retrieved, not in how the final sentence is
sampled.

Which is the argument this whole system was built on, arriving from the
opposite direction. The model is supposed to own exactly one decision -- what
to look at -- and that decision is the one that moves. Everything downstream of
it that matters is computed in code, which is why the 28 Nov reproduction
returned **7 MATCH of 9 with retrieval identical on all nine** while the prose
on one of them was only 47% similar. Status, figures, citations and route hold
*because* they are not sampled. Temperature was never the lever; moving work
out of the model and into code is, and that lever has been pulled since Round 1.

There is also a hard consistency reason not to set it now: the committed
answers were generated at the provider default, so code pinning temperature to
0 would no longer reproduce its own artifacts. A judge running the repository
would get a third thing.

**What to say if asked how repeatable this is.** Quote three numbers, in this
order: 7 MATCH / 2 CLOSE / 0 DIFFERENT on nine random questions with retrieval
identical throughout; seven of 100 answers moved on the full re-run, listed
individually in 2q; and one in five byte-identical at temperature 0, which is
the measurement that says where the variance lives. The third is the most
interesting of the three and the only one that was a surprise.

### 2s. The last public zero, and why it is still there (28 Nov)

After the 2q promotion, `r2-pub-049` is the only public question scoring zero:
it asks for an officially confirmed duration the corpus never confirms, answers
it anyway, and `audit.py` flags the contradiction in its own words -- "status is
answered but the answer reads like a refusal".

A fix exists on `determinism-and-refusal-gate` and is deliberately not merged.
It moves that flag out of the audit and into the honesty gate: when the
composer's answer *opens* with a refusal, the status follows the answer.
Measured over the 100 committed answers for no quota, the leading-clause test
fires on exactly one answer, r2-pub-049 -- while the obvious whole-text version
fires on two and the second is hidden r2-006, which opens with a certified time
of 26:28.42 and only later says what that time does not determine. Answering
with a caveat is correct and common, and the whole-text test destroys it. That
difference is the entire reason the test is where it is.

Gated on five questions: r2-pub-049 **0.00 -> 1.00** by the intended mechanism,
all three controls held, and **r2-pub-048 0.50 -> 0.00**. The regression is the
reason it stops here. 048's answer legitimately reports what a document says --
"the official record states that the duration could not be established" -- and
an attributed statement is content, not a refusal. A leading-clause test cannot
tell those apart. A second run showed 048 phrased differently and unaffected,
so the cost is intermittent and the expected value is roughly +0.75 of a point
against a tax measured at -1.00 on the public half of the previous re-run.

Promoting it needs another both-halves run at ~291 calls; about 146 remained in
the 28 Nov pool, and 29 Nov is the submission date. One run, no second to
recover from a draw like r2-pub-044 and r2-pub-047. **So the submission keeps
the measured 93.9% and the defect stays documented**, which is the same
arithmetic that held this fix's predecessor back on 27 Nov and the same
discipline that rejected the two changes in 2l.

The sharpening that would spare 048 -- ignore a refusal that sits inside an
attribution -- was written down here rather than attempted, because on 27 Nov
two sharpenings of a fix that already measured well both measured worse, and
one of them broke a control from 1.00 to 0.00. **On 29 Nov it was built and
measured anyway, and the result is 2t: the fix worked exactly as predicted and
was still not shipped.**

### 2t. The refusal gate: it worked, and it was still not shipped (29 Nov)

The sharpening 2s declined was built on submission day, on a fresh 500-call
pool with four hours to the deadline. It is on branch
`refusal-gate-attribution-aware`, with `scripts/replay-refusal-gate.py`.

**What it is.** `Agent.gate` turns `answered` into `not_in_corpus` when the
answer's **own first clause** says the value could not be established, unless
that clause **attributes** the statement to a source. Three things make it
narrow enough to be safe:

  * only the leading clause counts, so a caveat on a real figure is untouched
    -- hidden r2-006 opens with a certified 26:28.42 and then says what was
    never verified;
  * an attributed refusal is content, so r2-pub-048 keeps its 0.50 for
    reporting what the record says;
  * **`;` is a clause boundary**, and that is what makes the exemption safe
    rather than merely tidy. r2-pub-049 opened one draw with "There was no
    officially confirmed duration ...; the ... official record states ...".
    Without the semicolon the attribution leaks backwards across the clause
    and spares the one question the gate exists to catch. The whole-text,
    leading-clause and attribution-exempt variants were replayed over both
    complete runs on disk -- 200 answer samples, no model calls -- and only
    the semicolon-aware one fires on 049 in **both** public draws while
    firing on **nothing** in either hidden draw.

**What it measured.** A 14-call gate over one target and three controls:

| qid | before | gated | |
|---|---|---|---|
| r2-pub-049 | 0.00 | **1.00** | target |
| r2-pub-048 | 0.50 | 0.50 | control held -- the attribution exemption working |
| r2-pub-050 | 1.00 | 1.00 | control held |
| r2-pub-046 | 1.00 | **0.00** | control broke, and the gate cannot have caused it: it only ever emits `not_in_corpus`, and 046 came back `partial`. 046 also broke under the 27 Nov supersession gate, so it is a known coin flip. |

Then both halves on one code version, 292 calls. The gate delivered **exactly
its prediction**: r2-pub-049 `answered` -> `not_in_corpus`, 0.00 -> 1.00, and
**no regression anywhere was attributable to it.**

**The finding worth more than the fix.** r2-pub-050 fell 1.00 -> 0.00, and its
new answer opens "The provided corpus does not contain information regarding
whether the absence of a central operations-log entry proves that no equipment
pause happened" -- on a question whose expected status is `answered`. The gate
fired and converted it, which looks exactly like the gate breaking a good
answer. It was settled for **one call**: the identical answer, with the status
forced back to `answered`, scores **0.00 anyway**, because the judge's
objection is to the content -- "stating that the information is not in the
corpus when the key provides a direct answer". The composer wrote a
refusal-shaped answer to an answerable question; the gate only made the status
agree with it.

So the gate cost nothing here, and it still exposed a real limit: **when the
composer refuses a question it could have answered, the status is not the thing
that is wrong.** Making the status agree with a bad answer also zeroes that
answer's citation precision, and 050 is more than half of the whole run's
precision drop.

**Why it was not shipped.** The run passed both bars set before it ran --
mechanism confirmed, public accuracy not down -- and the package still lost:

| | tagged submission | the gated run |
|---|---|---|
| accuracy | 93.9% | **94.4%** |
| fully correct | 44/50 | 44/50 |
| status correct | **49/50** | 48/50 |
| citation recall | **0.900** | 0.897 |
| citation precision | **0.945** | 0.907 |

Weighted as the rubric weights them -- accuracy 40%, citations 10%, honesty
10% -- that is **+0.20 from accuracy, -0.21 from citations, -0.20 from
status: about -0.2 overall.** The four questions that moved were 049 +1.00
(the gate), 044 +0.50, 020 -0.25 and 050 -1.00; three of those four are
draw noise, and the noise ate the fix.

`main` was put back to `c9b9b3b` and the artifacts restored byte-identically.

**The lesson is about the bar, not the gate.** The rule fixed in advance was
"mechanism confirmed, and public accuracy must not fall". Both held, and
obeying it would have shipped a worse submission, because accuracy is one of
four graded numbers and the rule only named one. A decision rule written over
a single metric is not a decision rule -- it is the metric choosing for you.
This is the same failure as ranking three fixes on their targets alone in 2p,
one level up: there the missing controls were questions, here the missing
control was the rest of the rubric.

A second reason stands behind it: a fix worth +1.00 has to beat the draw-to-
draw swing to be visible at all, and +1.00 did not clear it. A fix would need
to be worth roughly two questions before a single re-run could demonstrate it.

> **Corrected on 1 Dec.** This paragraph used to open "the submitted public
> file is the better of two draws, so a third draw is expected to be worse than
> it before any fix is applied." That is wrong, and it was wrong in a direction
> that flattered nobody -- it accused the submission of a selection bias it
> does not have. The two runs it referred to are 92.3% (27 Nov) and 93.9%
> (28 Nov), and **2q above says plainly that they are different code versions**,
> before and after the calibration fix. They are not two draws of one system,
> so the better of them is not a cherry-pick; the submitted file is a single
> draw of a single version. 2y measures what a re-run of *that* version
> actually does, and finds its accuracy sitting on the mean rather than above
> it. The reasoning that leaned on this -- that a fix must beat a built-in
> regression -- survives on the swing alone, which 2x measured directly.

### 2u. Where the rest of the public loss actually is (29 Nov)

Six questions in the submitted public half score below 1.0, for 3.04 points.
The judge's own notes separate them into two mechanisms, and neither is
retrieval failing to find a document:

| qid | score | what the key wanted and did not get |
|---|---|---|
| r2-pub-049 | 0.00 | to decline; the answer gave values instead (fixed, 2t) |
| r2-pub-044 | 0.50 | the context of the July 1 allocation |
| r2-pub-047 | 0.50 | the signed certificate and event article confirming 40 |
| r2-pub-048 | 0.50 | the 11-minute spectator claim |
| r2-pub-024 | 0.66 | that all eight finalists had run under 10s in the semi-finals |
| r2-pub-041 | 0.80 | the provisional July 23 scoreboard, the 22:15 PDT signed decision |

Four of the five remaining are the same shape: **the answer reaches the right
conclusion and omits the specific facts that support it.** 041 says the blog
does not supersede the jury, correctly, and never says the jury decision was
signed at 22:15 PDT. 024 gives two of three supporting facts.

The free check that locates this. Whether such a fact was *available* to the
composer is not recorded -- a trace step stores its tool, token counts and
timing, not the evidence block, so the whole answer record is under 4KB. But
the citations are recorded, and the corpus is on disk, so the documents the
answer itself cited can be searched:

| qid | fact the key wanted | in the corpus | in the document the answer cited |
|---|---|---|---|
| r2-pub-041 | `22:15`, `Asante-Mensah`, `signed` | yes | **yes** |
| r2-pub-024 | `semi-final`, `under 10`, `9.9` | yes | **yes** |
| r2-pub-044 | `July 1`, `allocat` | yes (`July 1` x19) | **no** |

So 041 and 024 are composition, not retrieval: the composer cited a document
that contains the fact and left the fact out of the answer. 044 is the other
kind -- the fact is in the corpus but not in the document the answer cited.

**The caveat that keeps this honest.** "In the cited document" is a lexical
search over the whole document, and the composer is shown retrieved chunks
and parsed claims rather than whole documents. So this bounds the problem
rather than proving it: it rules out "the corpus does not hold it" and "that
document was never retrieved", and it leaves open whether the chunk carrying
the fact was in the evidence block. Settling that costs a run, because the
evidence block is not an artifact.

**Why it was not fixed on 29 Nov.** The prompt already instructs it. Line 107
of `COMPOSER_SYSTEM` says, of exactly the 041 shape, "say what it actually is
-- what it repeated or recycled, and from when", and 041 still omitted it.
Adding words to an instruction that is already present and already ignored is
the move 2p measured and rejected twice: the two more elaborate versions of
the calibration fix scored +1.00 and +0.50 against the simple one's +1.50.

And a prompt change cannot be gated the way the refusal gate was. It changes
generation everywhere, so its blast radius is unmeasurable offline and it
needs a both-halves re-run to ship honestly -- 292 calls, against the ~194
left after this one. On a day with one run in the budget, the change that can
be proven inert on 99 of 100 answers beats the change that might be worth
more and cannot be checked at all.

This is the first item for a round with quota to spare.

### 2v. The one number a judge would have recomputed differently (29 Nov)

The brief is explicit about `metrics.json`: "Every other number must match the
per-question values in your answer files. We recompute them from those files,
and a mismatch counts against repeatability." That check had never actually
been run from the outside, so it was: every field recomputed independently
from `answers_*.jsonl`, the way a judge would.

Fifteen of sixteen fields matched exactly on both halves, and every answer's
trace tokens summed to its stated totals. **`latency_ms_p50` did not.** The
file said 9901.0 on the public half; `statistics.median` says 10008.5.

Neither is wrong. `_pct` used nearest-rank, which returns an observed value;
`statistics.median` and `numpy.percentile` interpolate between the two middle
observations. With 50 questions there is no single middle, so the two
conventions genuinely differ. But only one of them is the number a judge
recomputing our file will get, and that is the only property that matters
here. `_pct` now interpolates, which agrees with `statistics.median` at q=0.50
and with `numpy.percentile`'s default everywhere.

`metrics.json` was regenerated **for no model calls** -- every figure in it is
derived from the two answer files, which did not change. Four numbers moved
(both halves' p50 and p95) and nothing else in the submission did: the answer
files, the query logs and the graph counts are byte-identical to the previous
tag.

Two tests hold it: one asserts `_pct` agrees with `statistics.median` at the
median, the other recomputes the token totals, question counts,
`not_in_corpus` counts, TigerGraph-step counts and the median latency straight
from the answer files and compares them against `metrics.json`.

**The lesson is the same one as 2t, pointed at the deliverables instead of the
code.** Six items were submitted and five of them had been validated by a tool
we wrote. `metrics.json` was the one we generated and never checked from the
outside, and it was the one with the discrepancy. A check you wrote and a
check they will run are not the same check until you have run theirs.

A second pass over the other requirements found nothing: the query logs for
both halves are committed and line up with the traces, the graph counts are
committed, `.env.example` lists every key, and locked dependencies were
already satisfied -- `requirements.lock.txt` pins all 99 resolved packages
while `requirements.txt` keeps the direct list as floors so an install still
resolves on a judge's machine. That split was deliberate and is left alone.

---

## Where this ended, and what a next round should do

The submission is `main` at the tag `r2-submission`: both halves from one run
of one code version, `check.py` rc=0 on both, public **93.9%** (44/50 fully
correct, 49/50 status, citation recall 0.900 / precision 0.945), hidden 50/50
with a TigerGraph step on every answer. On 29 Nov it was verified from a
**clean `git clone` with no local state** -- 114 checks and both validators
pass on a fresh copy, which is the form a judge would test it in.

What is worth doing next, in the order the evidence supports:

1. **The composer omitting facts from documents it already cited** (2w). Not
   0.54 points across two questions, as 2u estimated: measured properly on
   30 Nov it is **all 3.04 remaining points across all six**, because no public
   question fails on retrieval. One composer change — exhaust the facts in the
   cited documents, and never strengthen a source's hedge into a definite claim
   — touches every one of them. It is a prompt change, so it cannot be gated
   offline the way 2t's post-filter could; but it no longer needs a full half,
   because the 15-question gate in 2w covers 2.70 of the 3.04 points for about
   51 calls and carries nine controls.
2. **The refusal gate** (2t), which is finished, tested and measured on branch
   `refusal-gate-attribution-aware`. It delivers +1.00 with no attributable
   regression. It needs a day where a +1.00 fix can be distinguished from the
   draw noise around it -- which, measured, means two runs, not one.
3. **Nondeterminism is the binding constraint on improvement, not accuracy.**
   Measured on 30 Nov over six draws of the same 15 questions (2x): **sd 1.16
   points**, so a single draw resolves only a fix worth more than ~2.33 points
   against a remaining pool of 3.04, and a +1.00 fix needs about five draws an
   arm. The submitted 93.9% is a lucky draw worth about **93.5%** in
   expectation, and r2-pub-043, 046 and 050 each collapse to 0.00 in some draw
   while scoring 1.00 in the submission. Reducing the swing is worth more than any single fix: the
   route is the arithmetic rule (`arithmetic-not-the-model`), because every
   figure moved out of the composer and into counted graph rows is a figure
   that stops moving between runs.
4. **Do not set a promotion bar on one metric.** 2t passed a bar written over
   accuracy alone and would have shipped a package that was worse on
   citations and on status. Write the bar over every graded number.

## 2w. Every remaining public point is lost in the composer, not in retrieval — *30 Nov, measured offline, zero quota*

On 30 Nov the deadline moved to 2 December, so the six public questions that
lose the remaining **3.04 points** were re-examined properly. The question was
simple: for each losing question, does the document we *cited* contain the fact
the key says we missed? If yes the defect is composition; if no it is retrieval.

The answer is unambiguous, and it is not the answer 2j and 2u assumed.

**All six losses cite documents that contain every fact the key asked for.
Retrieval accounts for none of the 3.04 points.**

| Question | Lost | The fact we missed | Where it was |
|---|---|---|---|
| r2-pub-049 | 1.00 | status should be `not_in_corpus` | — (status, not a fact) |
| r2-pub-048 | 0.50 | the 11-minute claim | `SYN-LA28-S028`, which we cited and quoted: *"Reports of an equipment pause of 11 and 14 minutes could not be verified"* |
| r2-pub-047 | 0.50 | the signed certificate confirming 40 | `SYN-LA28-S004`, cited: *"40 athletes from 31 nations competed... Two of the 42 registered entries did not start"* |
| r2-pub-044 | 0.50 | the July 1 allocation context | `SYN-LA28-S030`, cited: *"Published: 2028-07-01... This assignment replaces draft v0.7"* |
| r2-pub-024 | 0.34 | all eight ran under 10s in the semi-finals | `Q116495917`, cited — the **next sentence** after the one we used |
| r2-pub-041 | 0.20 | provisional scoreboard, 22:15 signing, Asante-Mensah third | `SYN-LA28-S016` and `SYN-LA28-S031`, both cited, all three facts present |

Two corrections to earlier entries, both from the same cause. 2j called
r2-pub-044 the one question whose failure is retrieval; 2u repeated it. It is
not. The grep that produced that claim searched for `"july 1"`, and the
document writes the date as `2028-07-01`. A second grep missed r2-pub-040's
`22:15` because the answer rendered it `10:15 PM PDT`, and briefly made a
correct answer look incomplete. **An offline check that matches on surface form
will invent defects and hide them in equal measure; normalise dates, numbers
and number-words before concluding anything from a substring search.**

### The three composer behaviours behind it

1. **Omission.** A fact sits in a document the agent cited, sometimes in the
   adjacent sentence (024) or in the same sentence it quoted from (048), and
   the composed answer leaves it out. This is most of the loss.
2. **Over-assertion.** `SYN-LA28-S028` says a pause *"could not be verified"*
   and that the check *"could neither confirm nor rule out"* one. Our 048
   answer upgraded that to official records that *"specifically cite and
   reject"* the claims, and our 049 answer placed the 11- and 14-minute reports
   *"in the official record"*. The composer strengthens hedged source language
   into definite claims.
3. **Arguing from metadata instead of content.** On 041 the answer reached the
   right verdict by reasoning about source *classes* — "an official, final
   decision" versus "an unverified witness report of lower authority" — and
   never quoted the provenance facts that make the verdict checkable. The key
   wanted the facts. Reasoning about which source wins is not the same as
   saying what the winning source says.

### What this changes

- **Spend nothing on retrieval.** It is not the bottleneck and we can now
  demonstrate that question by question, which is a better answer to "how good
  is your retrieval?" than any aggregate number.
- **The refusal gate (2t) treated a symptom.** 049's status was wrong because
  the composer had asserted numbers the document did not support; the gate
  corrected the status and left the assertion. That is consistent with the gate
  delivering +1.00 on accuracy while *lowering* citation precision.
- **One fix, five questions.** A composer that is required to exhaust the facts
  in the documents it cites, and to preserve the modality of the source
  (`could not be verified` must not become `rejected`), is one change touching
  048, 047, 044, 024, 041 — and 049 through its cause rather than its symptom.

### The cheap gate this unlocks

A fix here is a prompt change, so it cannot be replayed offline the way 2t's
post-filter could (`gate-before-merge`, lesson 6). But it no longer needs a
full half. Scoring the public set costs one judge call per record, and
`run.py --only` answers any subset, so the gate is a **15-question set**:

```
tigergraph steps >= 10 and citations <= 2   -> 14 questions, plus r2-pub-024
```

Those 15 hold **2.70 of the 3.04** remaining points. The other 35 are all at
full marks. Nine of the 15 currently score 1.00 and are therefore controls
rather than targets — the structure `gate-before-merge` lesson 2 demands, and
here it falls out of the data instead of being chosen. r2-pub-046 and
r2-pub-050, the two questions known to swing a full point between draws, are
both in the set, so a repeat of the set measures the fix and the noise at once.

Cost: about 36 answering calls plus 15 judge calls, **~51 per draw** against
171 for the public half and 292 for both. Verified safe to run this way:
every `self.*` assignment in `Agent` is in `__init__` and the only `seen` sets
are function-local, so no state crosses questions and a 15-question draw is
per-question equivalent to the full 50.

## 2x. The noise floor, measured at last — and what it says about every fix we rejected — *30 Nov*

Every entry above that ends "cannot be distinguished from the draw noise"
rested on two anecdotes: r2-pub-046 and r2-pub-050 swinging a full point. On
30 Nov the deadline moved to 2 December, so the swing was measured properly.

**Method.** The 15 questions of 2w's gate set, answered five more times on the
unchanged submitted code, scored each time, and pooled with the submitted run:
six samples per question, ~51 calls a draw, writing only to a scratchpad so the
submitted answer files were never touched.

| | 018 022 023 028 039 040 | 024 | 041 | 043 | 044 | 046 | 047 | 048 | 049 | 050 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| mean of 6 | **1.00** | 0.65 | 0.81 | 0.83 | 0.67 | 0.83 | 0.47 | 0.67 | 0.17 | 0.67 |
| swing | 0.00 | **0.07** | 0.50 | 1.00 | 0.50 | 1.00 | 0.50 | 1.00 | 1.00 | 1.00 |

Subset totals: 11.96 (submitted), 12.96, 11.66, 10.46, 10.42, 13.10.
**Mean 11.76, sd 1.16, range 10.42–13.10.**

### Five things that follow, three of them uncomfortable

1. **A single draw resolves only a fix worth more than ~2.33 points** (2 sd).
   The entire remaining public pool is 3.04. Resolving a +1.00 fix takes about
   five draws per arm. This is the number behind every "unprovable in one run"
   in 2t and 2u, and it is worse than those entries guessed.
2. **The submitted 93.9% is a mildly lucky draw.** It sits +0.20 above the mean
   of six on this subset, so the honest expectation of the submitted code is
   **about 93.5%**. Say that number if a judge asks what a re-run would give.
3. **Three questions scoring 1.00 in the submission are fragile.** r2-pub-043,
   046 and 050 each collapsed to 0.00 in at least one draw. The submission is
   carrying roughly 0.67 points of luck in those three, and no fix is involved.
4. **r2-pub-049 scored 1.00 once on unchanged code.** Its expected value is
   0.17, not 0.00. So the refusal gate's measured "+1.00" (2t) was substantially
   recoverable noise rather than a point the gate created. Rejecting it was
   right, and this is the number that says so rather than the hunch that did.
5. **Only r2-pub-024 can be measured in one draw.** Swing 0.07 against
   0.50–1.00 for every other losing question. It is the single clean
   experimental endpoint in the whole public set, and any fix should be aimed
   there first for that reason alone.

### The verification pass, measured against that baseline

Branch `composer-verification-pass`, built the same day, after a ten-call probe
showed that a critic shown our finished answer and the documents we cited names
r2-pub-024's omission exactly, catches r2-pub-048's overstatement verbatim, and
returns nothing at all on three clean controls.

| | result |
|---|---|
| r2-pub-024 | **0.65 → 1.00**, outside its whole observed range of 0.60–0.67 |
| controls 018 022 023 028 039 040 | all held 1.00 |
| 13-question total | baseline 10.29 ± 0.80 → 10.13, **−0.2 sd: no change** |
| cost | **3.67 model calls per question against 2.42** |

The 024 result is causally clean, which is rare here: the trace shows
`llm_check` then `llm_revise`, and the clause the reviser added is the key's
third fact word for word. One question is not a package, so it is not merged.

**Two measurement mistakes made during this run, both worth keeping.**
r2-pub-041 and r2-pub-050 came back 0.00 and were briefly read as regressions
at −4.4 and −1.3 sd. They were not results at all: both records have an empty
trace and `route: "error"`, because 041 died on a 503 and 050 on a 504.
`run.py` writes a placeholder `not_in_corpus` for a crashed question, and a
scorer cannot tell that from an abstention. **Check for an empty trace before
reading any score as evidence about the code.** And the z-scores themselves
were over-trusted: a six-sample sd on a bounded, lumpy score says little about
its tails, so "outside the observed range" is the honest test and "−4.4 sd" is
not.

### Why it is not merged, and what to change first

Shown the whole evidence bag the composer sees — 22,182 tokens a question — the
critic found a defect on **1 of 13** questions. The same critic shown only the
cited documents found them on **6 of 10**. The implementation did not reproduce
the conditions the probe validated: it diluted the critic.

The branch now narrows the critic's input to `_cited_text()` and skips the pass
entirely when the citations have no prose behind them — a graph-row answer has
no document for a reader to compare against — which also removes most of the
+52% call cost. That change is untested against the judge. It needs a fresh
quota day, five draws an arm, and the bar written over accuracy, status,
citation recall *and* precision, not over accuracy alone (2t's lesson).

### 2y. The submission is a favourable draw on two of the four graded numbers, and re-tagging therefore has a price (1 Dec)

2x measured the draw-to-draw swing in **accuracy** and stopped there. That was
2t's mistake repeated one level down: accuracy is one of four numbers the brief
grades, and a swing measured in one of them says nothing about the other three.
Re-reading the same six runs for all four costs no quota at all.

**Method.** Six runs of the submitted code over the 15 questions that hold all
3.04 remaining public points: the submitted file plus the five draws of 2x.
Four of the 15 are dropped, because a provider 5xx left them with an empty
trace in at least one run (043 in draw 2, 047 in draws 3 and 5, 046 and 049 in
draw 5), and a crashed question is not a result -- scoring runs over different
question sets is exactly what manufactured the phantom -4.4 sd regression of
2x. That leaves **11 questions that ran in all six**, which is the only set on
which the six runs are comparable.

| run | accuracy /11 | citation recall | citation precision | status correct |
|---|---|---|---|---|
| **submitted** | **9.46** | **0.817** | **1.000** | **11/11** |
| draw 1 | 10.16 | 0.850 | 0.955 | 11/11 |
| draw 2 | 9.66 | 0.817 | 0.955 | 10/11 |
| draw 3 | 8.46 | 0.783 | 0.955 | 9/11 |
| draw 4 | 8.92 | 0.783 | 0.848 | 10/11 |
| draw 5 | 10.10 | 0.850 | 0.924 | 10/11 |
| | | | | |
| mean | 9.46 | 0.817 | 0.939 | 10.17/11 |
| sd | 0.67 | 0.030 | 0.051 | 0.75 |
| submitted beats | 2 of 5 | 2 of 5 | **5 of 5** | **4 of 5** |

**Accuracy is not the lucky part.** The submitted run's accuracy on these 11
questions is 9.46 against a mean of 9.46 -- the mean exactly, and below three
of the five re-runs. 2x's claim that "the submitted 93.9% is a lucky draw worth
about 93.5% in expectation" came from totals over per-run question sets of
different sizes, and it does not survive the common-set comparison. **93.9% is
a fair central estimate for accuracy.** Citation recall is likewise dead on its
mean.

**Two of the four are genuinely favourable, and they are the two nobody was
watching.** Citation precision came out at 1.000, better than all five re-runs
and 0.061 above the mean, and status correctness at 11/11, better than four of
five. Both are cases of the same mechanism: on a question where the composer
sometimes names an extra document or sometimes abstains, the submitted run
happened to take the clean branch every time. 050 abstains in two of five
re-runs and answers correctly in the submission; 046 flips out of
`not_in_corpus` once and scores 0.00 when it does; 039 cites one document in
the submission and two in all five re-runs.

Scaled to the full 50 -- and this is an extrapolation from 11 questions, not a
measurement, since the other 39 are at full marks and much steadier -- a judge
re-running the submitted code should expect accuracy near the reported 93.9%,
**about 48/50 status rather than 49/50, and citation precision near 0.93 rather
than 0.945.**

**What this costs us, and it is the useful part.** Promoting any change
requires a fresh both-halves run, and a fresh run resamples all four numbers,
not just the one the change was built to move. The expected price of resampling
is roughly **-0.8 status questions and -0.013 citation precision for zero
expected accuracy gain.** Weighted by the brief -- accuracy 40%, citations 10%,
honesty 10% -- that is a real debit, and a change has to beat it before the run
is worth making at all. The verification pass of 2x is worth +0.35 accuracy
points on a single question. **It does not clear the bar, so it is not merged
and the banked submission stands.** The branch keeps it, tested, for a round
that starts from a clean sheet.

This is the same lesson as 2t and 2p, arrived at from the third direction: a
decision rule has to be written over every number that is graded, and "re-run
and see" is itself an action with a cost, not a free look.

**Pre-registered, before the run (so it cannot be fitted afterwards).** One
full 50-question public re-run of the submitted code, scored, is worth its ~171
calls purely as a repeatability measurement: it is precisely what a judge who
re-runs will compute, and we would rather know it and publish it than be told
it. Fixed in advance:

1. The run is **for measurement and disclosure only.** The banked public and
   hidden files are not replaced, whatever it scores -- higher or lower.
2. Its figures go into the README as the measured spread, **whichever way they
   fall.** Reporting the better of two runs as "the" result is the dishonesty
   the brief's 10% is there to catch, and having written this down first is
   what makes the disclosure worth anything.
3. It is one draw, so it is reported as one draw, with the sd above beside it.

### 2z. The citation loss is two mechanisms, and both are deterministic (1 Dec)

Citation recall on the submitted public half is 0.900 and precision 0.945.
Where the recall goes is worth knowing exactly, and the answers file already
holds the answer -- no model, no database, no quota, 48 questions with gold
citations:

- **10 of 48 questions miss at least one gold document, 16 documents in all.**
  The other 38 are complete.
- **6 of 48 cite a document the key does not list.**

Eleven of those 16 fall into two families, and neither is retrieval:

**(a) The tally that cites one of the documents it counted -- 4 documents, all
in r2-pub-017.** The key wants the five film articles the comparison ran over;
the answer cites one. The code already knows the right set: `gate()` substitutes
the retrieved set when the composer cites *nothing* and the route computed a
tally, bounded at 25 documents so a sweep cannot trade a citation mark for a
precision one. It does not fire here, because the composer cited one document
rather than none. The condition is wrong -- "cited nothing" should be "cited
fewer than the arithmetic counted over" -- and one question holds a quarter of
the entire recall loss.

**(b) The document that was weighed and rejected, and so never cited -- 7
documents across 043, 046, 047, 048, 049, 050.** `SYN-LA28-S027`, a voice note
from the archery stands, is missed in three separate questions; the others are
an entry list, a venue-allocation draft and a volunteer notebook. These are the
low-authority side of exactly the disputes the questions ask about, and the
answers **reason over them in prose while leaving them out of the citation
list**: 048 discusses "a venue volunteer notebook reported a stoppage of
approximately 14 minutes" and 043 rejects "the July 27 directory entry", and
neither cites the document it is talking about.

So the citation set we build is *what the final claim rests on*, where the key
wants *the documents the question is adjudicating between*. For a question of
the form "does document X establish Y", X is gold whether or not it stands, and
the authority ranking of §"Deciding what to trust" is doing its job on the
answer and then quietly deciding the citation list too.

**Both are deterministic and neither is merged.** (a) is a one-condition change
in `gate()`; (b) is "cite what you weighed, not only what you kept", which is a
rule over an already-written answer rather than a prompt change -- the kind 2v
prefers, because it can be replayed over the committed answers for free. Fixing
the 11 would take per-question recall from 0.900 to roughly 0.96, about +0.6%
of the final score, which is comparable to the entire remaining accuracy pool.

They are not merged for the reason 2y prices out: promotion needs a fresh
both-halves run, a fresh run resamples all four graded numbers, and (b) in
particular trades recall against precision -- the exact trade that made the
refusal gate of 2t a net loss. Measuring it properly needs its own quota day
and a bar written over both halves of the citation metric. Recorded here as the
best-understood unspent point on the board.

> **Corrected the same day, by the check 2z said to run.** Both mechanisms
> above were written up as cheap and deterministic. Replaying them over the
> committed answers -- free, no quota -- shows neither is.
>
> **(a) is not a one-condition change; it is a trap.** The proposed condition,
> `entries > len(citations)`, fires on **24 of 50 public questions and 23 of 50
> hidden**, and recovers a gold document on three of them. On the other 21 the
> key wants a single document while the arithmetic counted 10, 44 or 478, so
> substituting the counted set would cite 478 documents for a question whose
> gold is one. Precision would collapse across half the submission to recover
> four documents. The existing "cited nothing" condition and the 25-document
> bound are not an oversight -- they are the reason this has not already
> happened, because when the composer cites nothing there is no precision to
> lose, and when it cites one correct document there is everything to lose.
>
> The key's own convention is what settles it. r2-pub-005 ("which Ron Howard
> films before 1995") has gold = the 4 films that match, out of 7 scanned.
> r2-pub-025 ("which event had the fewest nations") has gold = 1, out of 18
> scanned. Gold is the documents supporting the stated answer. **r2-pub-017,
> which lists all five candidates, is the outlier among 48 -- not a defect in
> our citation set**, and a rule fitted to it would be a rule fitted to the
> public key.
>
> **(b) trades at a worse rate than it buys.** All ten evidence-route questions
> are in the 15 that have six runs, so the union of their citations across
> those runs is a lower bound on what the composer ever thought citable. Taking
> the union -- the most generous version of "cite what you weighed" -- moves
> recall on that route from 0.600 to **0.720** and precision from **1.000 to
> 0.818**. Both numbers are inside the same 10%, and the trade is net negative,
> which is 2t's refusal gate again in a different costume.
>
> It also corrects the claim above that "neither is retrieval". **Seven of the
> 25 gold documents on that route are cited in none of the six runs** -- 050's
> volunteer notebook and voice note among them -- so they were most likely
> never retrieved, and that part of the citation loss is a retrieval gap after
> all, not a selection one. 2w's "zero of the remaining points are retrieval"
> was measured over *accuracy*, and does not transfer to citations.
>
> **What stands.** The under-citation on the evidence route is real: mean gold
> 2.5 documents, mean cited 1.5, and not one non-gold document cited anywhere
> on the route. There is genuine headroom. But the cheap version of taking it
> loses more precision than it gains recall, and the honest size of the prize
> is smaller than the paragraph above claimed. Recorded as understood, not as
> ready.
>
> Third time this project that a convincing paragraph has failed its first
> offline check (2p's `coverage_check` rule that would have fired zero times,
> 2w's surface-form grep, this). The replay is cheap and the paragraph is
> persuasive; run the replay first.

### 2aa. Quota stopped being the constraint, and the verification pass died anyway (1 Dec)

TigerGraph DevRel supplied a paid key on 1 Dec, capped at $50. The submitted
public half costs **$0.057** to answer and about $0.01 to score, so the cap is
roughly 600 full runs. Every decision in 2p through 2y was shaped by a 500-call
daily pool, and that pool stopped mattering.

It changed one conclusion and confirmed another.

**What it did not rescue.** With cost gone, the limit on the verification pass
of 2x is statistical power, and that was never a quota problem. Its measured
effect is +0.35 accuracy points -- one question, r2-pub-024, moving 0.65 to
1.00. The draw-to-draw sd of a full public half is about 0.70 points (2y).
Resolving a 0.35-point effect against a 0.70-point sd at two standard errors
needs **about 32 draws per arm**: $4.48, and **24.5 hours of wall clock** at
~23 minutes a draw, sequential because TigerGraph is already holding 5.97 GB
of its 7.75 GB limit and a second answering process risks an OOM that would
take the database down mid-run. The submission form arrives 2 Dec.

So the pass stays on its branch for a second and better reason than 2y's
price list: **it is not measurable in the time available, at any cost.** A fix
worth one question in fifty cannot be told from noise by any number of runs we
can actually complete, and merging it on the strength of a mechanism we like
is what 2p and 2t were about. The branch keeps it with its 124 tests, including
the one proving it cannot move status or citations.

**What the key does buy** is the pre-registered run of 2y, properly powered:
five full 50-question draws of the submitted code rather than one, which turns
the repeatability disclosure from an extrapolation off 11 hard questions into a
direct measurement of all four graded numbers on the whole half. That is ~$0.35
and about two hours, and it is the one thing on the board whose value does not
depend on winning an argument about noise.

**On spending it responsibly**, since the key is capped and shared: pacing is
cut from 4.5s to 0.6s between calls for measurement runs, which only shortens
sleeps; no run is launched without a record count and a cost line; and nothing
loops unattended.

> **Corrected within the hour, by the first draw.** The 24.5-hour figure above
> is wrong, and it was wrong because it priced wall clock at free-tier latency.
> On the paid key a question takes a **median 2.86s against the submitted run's
> 10.0s**: the first full 50-question draw answered in **2.9 minutes** and
> scored in 62 more, for **about 4 minutes a draw**, at $0.0559 and with no
> provider crashes. Thirty-two draws an arm is therefore ~2.1 hours an arm and
> ~4.3 hours for both, not 24.5 -- an overnight job, not an impossible one.
>
> So the verification pass is measurable after all, and the honest reason to
> gate it is that 2x measured the *unnarrowed* critic. The narrowed one, which
> found defects on 6 of 10 questions in the probe against 1 of 13 when shown
> the whole evidence bag, has never been run against the judge. Its effect
> might be +0.35 points and might be several times that, and guessing which is
> exactly what the last week was spent learning not to do. The plan is a pilot
> of ten draws an arm -- 80 minutes, $1.40, resolving anything above ~0.6
> points -- and an extension to 32 an arm only if the pilot's point estimate
> and all four metrics justify it.
>
> **A second thing the latency finding changes.** `latency_ms_avg` in the
> submitted `metrics.json` is 18.2s with a 10.0s median, and the README already
> explains that most of it is `LLM_MIN_INTERVAL_SEC` pacing and how to subtract
> it. On the paid key the same code runs at a 2.86s median. That is a 3.5x
> better efficiency figure available for the price of a re-run, against 2y's
> expected cost of about 0.8 status questions -- a genuine trade rather than an
> obvious one, and one to decide with the measured distribution in hand rather
> than now.

### 2ab. The judge is not the noise. The composer is. (1 Dec)

Every variance figure in 2x, 2y and 2aa was measured by re-answering and
re-scoring together, which conflates two sources: our composer writing a
different answer, and the judge -- itself an LLM -- grading the same answer
differently. Separating them costs 100 judge calls and about $0.015, and it
should have been the first thing measured rather than the last.

**Method.** One answers file, unchanged, scored three times.

| | accuracy | total points |
|---|---|---|
| original scoring | 92.64% | 46.32 |
| rescore A | 92.70% | 46.35 |
| rescore B | 92.72% | 46.36 |

**The judge agreed with itself on 48 of 50 questions exactly**, and the two it
did not were partial-credit wobbles of 0.04-0.09 (r2-pub-020 at 0.66/0.60/0.70,
r2-pub-024 at 0.66/0.75/0.66). **Judge-only sd is 0.021 points -- 0.04% of
accuracy.**

Set against a per-draw sd of roughly 1.2 points when the answers are
re-generated, the grader contributes under 2% of the spread. Three
consequences:

1. **The measured variance is real.** It is our system producing different
   answers, not a flaky scorer, so the disclosure in the README is a statement
   about the system and not about measurement error.
2. **Every A/B in this document was fairly measured.** A +0.35-point effect was
   never at risk of being drowned by grading noise; it was drowned by composer
   noise, which is a fact about the fix and not about the instrument.
3. **A re-scored submission is stable.** If the judges re-score our submitted
   file rather than re-running it, they should land within 0.1 points of the
   reported 93.9%. It is re-*running* that moves the number, not re-grading.

> **Correction, 2 Dec.** Point 3 is an extrapolation and it is too tight. The
> file measured above is one of the draws, not the submitted file, and nobody
> had run this experiment on the artifact the claim is about. Done properly,
> the submitted file re-scores across **93.3-93.9**, not 93.9 +/- 0.1 -- see
> 2ah. Points 1 and 2 are unaffected: the composer still contributes about
> six times the grader's spread.

This also puts the cheapest possible floor under the arithmetic thesis: the
parts of an answer that come from counted rows do not move between runs at all,
and 2ac below measures how much of a whole answer record is bit-identical
across re-runs.

### 2ac. Fifteen full re-runs: the submission is a favourable draw on three of four numbers (1 Dec)

The run 2y pre-registered, done properly on the paid key: **15 independent
full 50-question public runs of the submitted code**, same corpus, same graph,
nothing changed between them. 750 questions, zero provider crashes, $0.84.

| | submitted | mean of 15 | sd | range | submitted beats |
|---|---|---|---|---|---|
| accuracy | **93.9%** | 92.04% | 1.69 | 89.5-95.1 | 13 of 15 |
| status correct | **49/50** | 47.07 | 0.70 | 46-48 | **15 of 15** |
| citation recall | 0.900 | 0.903 | 0.015 | 0.877-0.920 | 6 of 15 |
| citation precision | **0.945** | 0.932 | 0.013 | 0.900-0.945 | 13 of 15 |

All four figures are `score.py`'s own, read from each draw's `score.json`
rather than recomputed -- an earlier version of the analysis script averaged
citation precision over all 50 questions and counted a question with no gold
documents as 1.000, giving 0.927 where `score.py` says 0.945. A judge
recomputing will run `score.py`, so `score.py`'s definition is the only one
that may sit in a table beside the reported numbers.

**This corrects 2y twice.** 2y worked from the 11 hard questions that ran in
all six free-tier draws and concluded accuracy sat on the mean and the
resampling cost was "about -0.8 status questions". On the full 50 the submitted
accuracy is **+1.10 sd above the mean**, and the status cost of a re-run is
**-1.9 questions, not -0.8**. Both errors came from generalising a subset of
the hardest questions to the whole half, which is the same mistake as 2p's
targets-without-controls in a third costume.

**Status is the outlier and it is not comfortably luck.** 49 is +2.75 sd above
the mean and **no draw out of 15 reached it** -- the best was 48. Two questions
account for most of it: r2-pub-048, whose gold status is `partial`, is right in
the submission and wrong in 14 of 15 draws; r2-pub-046 is right in the
submission and wrong in 9 of 15. r2-pub-049 is wrong in the submission and in
all 15, so that one is a genuine defect rather than variance.

**The decision, and it is now well evidenced: the banked submission stands.**
A fresh both-halves run is expected to cost **-1.9 accuracy points, -1.9 status
questions and -0.013 citation precision**, for no expected gain on recall. The
only thing it would buy is the latency figure, and 2ad shows that can be
published without re-running. This also retires the verification pass for a
fourth time: if the submission is not being re-run, no change to the answering
code can ship this round at all.

**What a re-run actually looks like**, which is the disclosure the README now
carries: 2 of 15 draws reached 93.9% or better, and **3 of 15 landed below
90.5%**. A judge who re-runs once has a real chance of seeing roughly 90%
against our reported 93.9%, and would be right to ask about it. Better that
the README answers the question before it is asked.

### 2ad. The efficiency figure improves 4x for free, without touching the submission (1 Dec)

The submitted `metrics.json` reports `latency_ms_avg` 18.2s, p50 10.0s, p95
**47.5s**. §9 and the README already explain that most of it is
`LLM_MIN_INTERVAL_SEC` pacing on a free-tier key and give the arithmetic to
subtract it, which is the honest thing to do with a figure that looks bad. It
is still a figure that looks bad, and a p95 of 47.5s invites the question.

The 15 draws answer it with a measurement rather than an explanation. Same
code, same prompts, same token counts, paid key, pacing at 0.6s:

| | submitted (free tier) | 15 paid draws, mean | range |
|---|---|---|---|
| latency avg | 18,216 ms | **4,624 ms** | 3,445-7,721 |
| latency p50 | 10,008 ms | **2,860 ms** | - |
| latency p95 | 47,528 ms | **7,698 ms** | 4,790-13,780 |
| 50-question run | 911 s | **175 s** | - |
| llm calls / question | 2.42 | 2.43 | 2.38-2.50 |
| cost / question | $0.00114 | $0.00112 | - |

The call count and the cost are unchanged, which is the point: **the latency
was waiting, not work, and now it is measured instead of argued.** Zero
provider 5xx in 750 questions on the paid key, against failures in three of
five earlier free-tier draws, is a second thing the free tier was costing us.

**This is published beside the submission, not as the submission.** The answer
files stay as they are, because 2ac prices a re-run at -1.9 accuracy points and
-1.9 status questions and the efficiency gain does not need one: the figures
above are reproducible from `data/results/r2/repeatability.json`, which carries
all 15 draws' metrics, and the submitted `metrics.json` still describes the
submitted run. A judge gets the better number and the audit trail without us
trading 40%-weighted accuracy for a 10%-weighted latency.

### 2ae. The tier is not the explanation: the status advantage is luck (1 Dec)

2ac left one thing open. The submitted run scored 49/50 on status, +2.75 sd
above the mean of 15 paid re-runs and better than every one of them, and the
submission was produced on a **free-tier** key while all 15 draws used a
**paid** one. A serving difference would have been a tidier explanation than a
one-in-fifteen draw, and it mattered: if the tier were responsible, the README's
"expect 47 of 50" would be wrong.

The first attempt to test it failed usefully. A full free-tier draw aborted
after 22 of 50 questions on eight provider 5xx, with latencies up to 330s, and
every question it did reach is one that scores 100% on either key -- so it
measured the abort and not the tier. (It also explains the two crashes 2x
originally read as regressions: the free tier is simply flaky.)

**The targeted retry.** Two free-tier draws of exactly the 15 questions that
hold the gap, scored on the paid key -- the judge is a separate call whose own
variance is sd 0.021 (2ab), so which key grades is immaterial.

| | free tier | paid |
|---|---|---|
| status correct on the 15 | **20/27 (74.1%)** | 185/225 (82.2%) |
| r2-pub-048 (gold `partial`) | 0/2 | 1/15 |
| r2-pub-046 (gold `not_in_corpus`) | 1/2 | 6/15 |
| r2-pub-049 (gold `not_in_corpus`) | 0/1 | 0/15 |

**There is no free-tier advantage. If anything the free tier is worse.** So the
tier is removed as an explanation, and the submitted 49/50 is what it looked
like: a favourable draw. r2-pub-048 is right in the submission and wrong in 17
of the 18 runs now measured across both keys, and r2-pub-046 in 9 of 17 -- two
coin flips that both came up our way on the day.

Three things follow:

1. **The README's disclosure stands as written.** A judge re-running should
   expect about 47 of 50 statuses on either key.
2. **The decision not to re-tag is firmer, not weaker.** The status advantage
   cannot be recovered by choosing a key; it can only be lost by re-running.
3. **r2-pub-049 is the one real defect in the set** -- wrong in the submission
   and in all 18 runs on both keys. It is the refusal case 2t built a gate for
   and then correctly declined to ship, and it remains the single
   best-understood unspent point on the board (2z notwithstanding).

The cost of settling this was two free-tier draws and 30 judge calls on the
paid key, about $0.01. The cost of not settling it would have been a published
figure resting on an untested assumption, which is what 2w, 2y and 2z were each
corrected for.

## 2af. The documented build never worked, and nobody had run it — *2 Dec, repeatability 15%*

Risk 3 is "the build fails on the judges' machine", worth up to 15%. It was
written on 24 Nov, mitigated, and marked **"Done, and verified"**. What was
actually verified was that `requirements-r2.txt` *resolves* on a clean 3.12.
Nobody then typed `./build.sh`.

So on the last day, with nothing left to spend on the answering path, the thing
to do was obvious and nine days late: `git clone` the repository from the remote
into an empty directory and run the README from the top as a judge would.
Three defects, in the first command.

**One — it exits 1 before doing anything.**

```
$ ./build.sh ~/Downloads/r2/corpus.jsonl
need Python 3.10 or newer (3.12 is what this was built and run on).
found: Python 3.9.6
```

Risk 3 saw this exact thing -- "a fresh venv on this machine's default
`python3` (3.9) fails deep in dependency resolution" -- and fixed the
*diagnosis*. The script now checks the version first and prints a correct,
helpful message instead of failing obscurely two hundred lines later. It still
exits 1, and `python3.12` was on the PATH the whole time, one directory along
from the 3.9.6 that ships with the macOS Command Line Tools. `.python-version`
says 3.12 and nothing reads it, because pyenv is not installed here.

A good error message is not a working command. `build.sh` now tries `$PYTHON`,
`python3`, then `python3.13`, `3.12`, `3.11`, `3.10`, and takes the first that
is new enough; `PYTHON=` still wins outright, and the old message survives for
a machine that genuinely has nothing.

**Two — a first build installs no queries, and a second build cannot run at
all.**

`src/r2/load.py` applies the schema in its default mode and installs the 32
GSQL queries in its `--skip-schema` mode, and those are the two branches of one
`if`. `build.sh` always called the default. So:

- **A first build loads the graph and installs none of the queries.** Those 32
  installed queries are the agent's entire route to the data, so what a judge
  gets from a clean machine is a fully loaded, unqueryable graph. It never
  showed here because these queries have been installed on this container since
  the day they were written.
- **A second build dies on the schema job**, which is `ADD VERTEX Document`,
  not `CREATE OR REPLACE`:

  ```
  Semantic Check Fails: The vertex name Document is used by another object!
  Failed to create schema change jobs: [r2_build_schema].
  ```

  exit 1, before loading a row.

The README said the opposite, in the quickstart, in bold: *"`build.sh` is safe
to re-run: every GSQL object is `CREATE OR REPLACE` and every row is upserted
by primary id, so a second run converges on the same graph rather than failing
or duplicating."* The upsert half is true. The GSQL half was never true of the
schema job -- and `queries.install` carries a comment saying it is `CREATE OR
REPLACE` because *"plain CREATE QUERY fails on the second run, which is
precisely the failure a judge would hit re-running build.sh"*. Whoever wrote
that had the failure mode exactly right and left the call behind a branch the
script never took.

`build.sh` now asks the database whether the schema is there, applies it only
when it is not, and then always takes the `--skip-schema` pass -- the one that
installs the queries. The first version of that check was itself wrong:

```sh
if docker exec ... gsql "USE GRAPH $GRAPH
LS" | grep -q 'VERTEX Document('; then
```

`grep -q` exits at the first match, gsql takes SIGPIPE for it, and under `set
-o pipefail` the pipeline reports 141 -- so the test said "no schema" on a graph
that had one and walked straight back into the failure it was added to prevent.
Captured into a variable and matched with `case`, it works.

**Three — `requirements-r2.txt` is missing `tiktoken`, so the chunk step dies
on every clean install.**

With the first two fixed, the build got through the schema, the queries, the
structure and all 96 claims, and then:

```
loading chunks (local BGE embeddings)...
No module named 'tiktoken'
```

`src/common/chunking.py` imports `tiktoken` at module level, `load.py` imports
*that* inside `load_chunks()`, and so no top-level import of the Round 2 path
ever reaches it. The file's own header says it is "the transitive closure of
what `src/r2/` and the parts of `src/common/` it uses actually import, computed
from the installed metadata of the virtualenv that produced the submitted
results" -- and a closure computed from installed metadata cannot see an import
the walk never performed. Every machine here has had tiktoken since Round 1.

This is the one that would have cost the most. The text layer -- `Chunk`, the
768-dim vectors, every `vector_search_chunks` and `chunks_containing` call --
is loaded by exactly that step, so a judge following the README gets a graph
with no text path and an agent that fails on every prose question.

**The gate, so it cannot come back.** `tiktoken==0.14.0` is now listed, and
test 115 reads the imports out of `src/r2/` and `src/common/` with `ast`
(walking the whole tree, so imports inside functions count), maps each
third-party module to the distribution that provides it, and fails if
`requirements-r2.txt` does not list it. Removing the new line makes it fail
with `tiktoken (provided by tiktoken)`, which is the check being verified
against the defect rather than against its own author's intentions.

**Why none of this touches the answering path.** `git diff
r2-submission^{commit} main -- src/ ':!src/r2/ui.py'` is empty, so every claim
resting on the answering code being the tagged code holds unchanged. The
one-line fix that would be cleaner -- moving `queries.install(conn)` out of the
`else` in `load.py` -- is written up here and deliberately not made.
`build.sh`, `requirements-r2.txt`, `.gitignore` and one added test are the
whole change here.

> **Note, later on 2 Dec.** The exclusion above was added when `src/r2/ui.py`,
> the Streamlit demo page, was corrected -- it listed 31 of the 32 installed
> queries while the chart beside the table showed the 32nd being called, and it
> displayed the submitted run's numbers with no mention of the spread in 2ac.
> That page is not the answering path and nothing the agent imports can reach
> it; test 116 walks the import graph from `run.py`, `ask.py` and `agent.py`
> and asserts `src/r2/ui.py` is not in it, so the exclusion is checked rather
> than asserted. Stating "the answering path is unchanged, and here is the
> command" is worth more than keeping a blunter claim true by leaving a wrong
> number on the page a judge actually looks at.

**Verified end to end, not asserted:**

Everything below was run from the clean clone, with the fixes in place and no
`PYTHON=` set, against the container the submitted answers were produced on.

- **`./build.sh <corpus>` exits 0 in 17m 43s.** The load step reports `built in
  1040s`; of that, **5m 26s is TigerGraph compiling the 32 queries** (`Query
  installation summary: succeeded: 32, skipped: 0, failed: 0`) and almost all
  the rest is re-embedding 16,377 chunks on-device. Worth saying out loud
  before anyone runs it in a call.
- **The idempotence claim is now tested rather than printed.** After that full
  re-load, `python -m src.r2.counts` reproduces **all 33 numbers** in the
  tagged `data/results/r2/graph_counts.json` byte-identically -- the file does
  not even come out dirty in `git status`. Upsert-by-primary-id converges, as
  the docstring always claimed; what did not work was ever getting to it.
- **The closing checks run, and the one failure is the honest one.** The build
  ends with the test suite (`114/114` in the clone, `116/116` here with the new
  test) and `src.r2.smoke`, which returned evidence on **9 of the 10 route
  cases**. The tenth is `evidence`, which needs one model call to select a
  source document, and a clean clone has no key: it stops with
  `ConfigError: GOOGLE_API_KEY is not set` and points at `./offline.sh`. So a
  **keyless** build is complete except for the single route that cannot be
  exercised without a model, which is exactly what the README promises.
- **And the thing that would actually end the hackathon, checked rather than
  assumed.** `git grep -nE 'AQ\.[A-Za-z0-9_-]{20,}|AIza[A-Za-z0-9_-]{30,}'`
  over every tracked file returns nothing; the same pattern over
  `git log --all -p` returns **0** matches in the whole history; and `.env` has
  never appeared in any commit. The organisers' rule is that a leaked key is a
  disqualification, which makes it the one risk in this document worth
  re-verifying on the last day rather than trusting a `.gitignore` line.

**What this cost and what it says.** Three defects and one self-inflicted bug
in the fix, found in an afternoon, in the part of the repository that nine days
of risk logging had marked done. None of them were visible from reading the
code -- the interpreter check *is* correct, the `if/else` *is* exhaustive, and
the requirements file *was* generated by a real tool. All three needed someone
to type the command on a machine that was not this one. It is the same lesson
as 2w, 2y, 2z and 2aa, which is now five for five: **the claims that failed
this week were the ones nobody had executed.** The difference here is that the
unexecuted claim was not a figure in a document, it was the first line of the
README.

## 2ag. 43 medal lines produce no edge, and it costs nothing — *2 Dec, measured*

Found while checking a README sentence rather than looking for a bug. The
schema docstring and the README both say "this corpus has **357 events**
awarding two bronzes, frequently to the same nation", which is the whole
argument for `DISCRIMINATOR(medal, recipient)` on `MEDAL_FOR`. Counted from
the parse, it is exactly right: of 2,750 event records, 2,359 have one bronze
line, 357 have two and 34 have none.

Counted from the **graph**, it is 355. The two-event gap is the finding.

**Why.** `MEDAL_FOR` runs Nation → OlympicEvent, so a medal line with no
parsed NOC produces no edge at all. **43 lines across 17 events have no NOC**,
because the NOC is glued to the recipient string rather than sitting in its own
field:

```
'CANPatrick Chan, Kaetlyn Osmond, Gabrielle Daleman, Meagan Duhamel, ...'
'CAN (4th title)'
```

They are team events, mostly: the figure skating team event at 2014, 2018 and
2026, both 2024 volleyball tournaments, the 2010 men's curling, the 2020 judo
mixed team, the 2012 and 2024 tennis mixed doubles. So the affected medal
tables are short by up to 43 of about 8,536 lines -- **0.5%** -- and the
affected events carry no individual athlete either, so they have no `WON` edge
to lose.

**What it costs: nothing measurable, and that is measured, not hoped.** Mapping
all 17 events onto every `computed` scope and every citation in both submitted
answer files:

- **Public:** exactly one graded question is in scope. `r2-pub-007` tallies
  medals by nation for judo at 2020 Summer, which contains
  `Q65235579 Judo at the 2020 Summer Olympics – Mixed team` and its four
  NOC-less lines. It **scores 1.0**, status correct, citation recall 1.0 --
  the missing lines do not move the top nation. One other question,
  `r2-pub-012`, cites an affected event but asks nothing that aggregates it.
- **Hidden:** no affected event falls inside any of its 32 `computed` scopes
  (biathlon and speed skating at 2026 Winter, taekwondo and wrestling at 2028
  Summer, `individual gold per athlete, 2028 Summer`, the per-edition
  competitor and nation counts, and the film tallies). The only 2026 event
  affected is figure skating, which nothing asks about, and no affected event
  is at 2028 at all.

**Not fixed, on purpose.** The fix is in `src/r2/parse.py` -- strip a leading
NOC token off `recipient` when the `noc` field is empty -- and it would change
the graph, which would change what the submitted answers reproduce against.
2ac priced a re-run at about 1.9 accuracy points and 1.9 statuses, and this
defect is worth 0.0 on the measured set. Declining it is the same arithmetic
that declined the verification pass and both citation fixes.

**What it is worth saying anyway:** the `DISCRIMINATOR` argument stands and is
now bounded. 357 events really do award two bronzes; 355 of them carry two
distinct edges; the two that do not are not a discriminator failure but a
parse failure in a different place, and the first thing a next round should do
to the ingestion path is make a medal line with no NOC **loud** instead of
silently edge-less. `_batched` already refuses to let a *rejected* upsert pass
quietly; a row that was never submitted is the case it cannot see.

## 2ah. The submitted file had never been re-scored, and it moves six times further than published — *2 Dec, honesty 10% + accuracy 40%*

2ab measured how much the judge disagrees with itself, concluded "sd 0.021
points", and turned that into a published promise: a judge re-scoring our
submitted file "should land within 0.1 points of the reported 93.9%". That
sentence is in the README, the live runbook and the submission text.

**It was measured on a different file.** 2ab scored one of the 15 re-run
draws three times. The submitted file -- the one the claim is actually about,
the one the judges will grade -- had been scored exactly once, on 29 Nov, and
that single score is the committed 93.9%. This is the fifth time this week a
published claim turned out to be an extrapolation nobody had executed against
the thing it described.

**Method.** `src/r2/score.py` run three more times against the unchanged
submitted `answers_public.jsonl`, with `--out` pointed away from the committed
`score.json` so the artifact could not be overwritten by its own re-check.
Same judge model, same gold file, 150 judge calls, about $0.02.

| | accuracy | fully correct | status correct | recall | precision |
|---|---|---|---|---|---|
| committed (29 Nov) | **93.9%** | 44/50 | 49/50 | 0.900 | 0.945 |
| rescore A | 93.3% | 44/50 | 49/50 | 0.900 | 0.945 |
| rescore B | **93.9%** | 44/50 | 49/50 | 0.900 | 0.945 |
| rescore C | 93.5% | 44/50 | 49/50 | 0.900 | 0.945 |

Mean **93.65**, sd **0.26**, range **93.3-93.9**. So the honest figure is
*within 0.6*, not within 0.1 -- and 93.9% is the top of the observed range
rather than its middle. Four of the five reported numbers are bit-stable: 44,
49/50, 0.900 and 0.945 did not move once in four passes, because status and
citation overlap are computed, not judged.

**The whole gap is one question.** `r2-pub-041` grades 0.80 twice and 0.50
twice; `r2-pub-024` moved once, 0.66 to 0.75. Nothing else differed at all.
The question asks whether a blog published on 24 July supersedes an athletics
jury result. Our answer gets the verdict right (no) and the authority argument
right (publication time confers no authority), but the key also names two
concrete facts -- that the blog republishes a *provisional 23 July* scoreboard,
and that the signed jury decision at 22:15 PDT confirmed Sipho Asante-Mensah
third -- and our answer states neither. A grader crediting the reasoning gives
0.80; one counting the key's facts gives 0.50. **The lower grade is the better
one**, which makes 93.9% the generous reading of our own file.

**Nothing is changed in the submission.** The committed `score.json` is the
scoring that was run at submission time and it stays; re-scoring to pick the
friendlier of several passes is the same error as re-running to pick the
friendlier of several draws, and 2y forbids both. What changes is the claim:
the README, `repeatability.json`, the runbook and the live pack now say
93.3-93.9 and name the question responsible.

**Why this was worth $0.02 on the last day.** Accuracy is 40% of the score and
93.9% is the single number on the front of everything we hand in. A judge who
re-scores and reads 93.3 against our "reproduces to within 0.1" has caught us
overstating -- on the one weight where overstating is itself the thing being
measured. Volunteering 93.3-93.9 with the responsible question named costs 0.6
points of headline and buys the 10% honesty weight outright.


## 2ai. The baselines, and the confound I nearly published — *4 Dec, accuracy 40% + honesty 10%*

Round 2's submission form asks for accuracy, tokens and latency for basic RAG
and GraphRAG on the 50 public questions, beside the agentic system. Nothing in
this repository had them: `docs/blog-post.md` compares six pipelines, but on
Round 1's corpus, Round 1's 100 questions and exact-match scoring. None of
those numbers transfer.

**The design.** A three-way comparison is only worth reading if one thing
differs between the rows, so `baselines/` shares everything with the submitted
agent by import rather than by copy: the answering model, the 200-line
`COMPOSER_SYSTEM` prompt, the `Composed` output schema, `Trace` for counting
tokens and latency, and `src/r2/score.py` for grading. Handing the baselines a
thinner prompt would have measured prompt tuning and called it architecture.
Only the retrieval differs:

| | evidence the model sees |
|---|---|
| basic RAG | vector search over chunk embeddings -> chunk text |
| GraphRAG | the same search -> the entities those documents describe -> one hop out (`baseline_hop`) -> graph facts and claims, **plus** the chunk text |
| agentic | plan, route, 32 installed queries, arithmetic done in code |

Nothing under `src/` changed: the package sits outside it, imports it, and is
never imported by it, so `git diff --stat r2-submission src/ ':!src/r2/ui.py'`
is still empty.

**The first result, and why it was wrong.** GraphRAG came in at 53.5% against
basic RAG's 61.2% -- *below* the baseline it was supposed to improve on, worse
on 15 questions and better on 3. There was a tidy story ready for it, and it
was this project's own thesis: one-hop facts hand the model an argmax to
perform, the model performs it badly, and the agentic system wins because the
arithmetic leaves the model. Two questions appeared to show exactly that.
`r2-pub-027` ("which shooting event had the fewest nations") scored 1.0 under
basic RAG and 0.0 under GraphRAG, which had every event's `nations=` count in
front of it and still answered "Mixed skeet team, 13 nations".

The story was wrong, and the giveaway was in the configuration rather than in
the data: basic RAG retrieved 12 chunks and GraphRAG retrieved 8, because the
graph facts were taking the rest of the budget. The graph had not misled the
model. The graph had **displaced the text**.

**The control.** GraphRAG re-run at 12 chunks -- the same budget basic RAG
gets, making its evidence a strict superset of basic RAG's:

| pipeline | accuracy | fully correct | status correct | tokens/q | latency avg |
|---|---|---|---|---|---|
| basic RAG | 61.2% | 22/50 | 33/50 | 9,252 | 4.7s |
| GraphRAG (8 chunks) | 53.5% | 18/50 | 34/50 | 9,441 | 4.7s |
| **GraphRAG (12 chunks)** | **63.3%** | 23/50 | 38/50 | 12,774 | 4.7s |
| agentic GraphRAG | 93.9% | 44/50 | 49/50 | 10,506 | 18.2s |

Both example questions recover at 12 chunks: `r2-pub-027` and `r2-pub-046` go
0.0 -> 1.0. At equal budget GraphRAG is worse than basic RAG on 3 questions and
better on 7, which is the small positive effect you would expect, not a
reversal. The 53.5% row is kept in `comparison.json` rather than deleted,
because a comparison that shows only the friendlier of two runs is the same
error as 2y and 2ah.

**What the numbers actually say.**

- The graph by itself is worth about **two points** (61.2 -> 63.3). The agent
  on top of the graph is worth **thirty** (63.3 -> 93.9). Round 1 found the
  same shape: RAG and GraphRAG tied at 67% and the agent took it to 99%.
- Status is where the gap is widest: 33 -> 38 -> **49 of 50**. Knowing when the
  corpus is silent is not a retrieval problem.
- **The agentic system is cheaper than the GraphRAG baseline**: 10,506 tokens
  a question against 12,774, and $0.00114 against $0.00134. Retrieving
  precisely costs fewer tokens than stuffing twelve chunks into the prompt. It
  pays for that in latency -- 18.2s against 4.7s -- and that is the real trade,
  not tokens and not cost.
- Evidence budget is a bigger lever on the baselines than architecture is:
  moving GraphRAG from 8 chunks to 12 moved it 9.8 points, nearly five times
  what adding the graph was worth.

Cost of the three runs and three scorings: about $0.12.

## 2aj. The cost decomposition runs the other way from the accuracy one — *4 Dec, efficiency 10% + live judging 15%*

A reader left a comment on the Round 1 write-up -- not a judge, not anyone
connected to the hackathon, just someone who read it -- making the sharpest
criticism this project has received, and it was not about accuracy.
Paraphrased:

> The 29-versus-3 split is an *accuracy* decomposition, and the cost
> decomposition runs the other way. The graph layer is paid once at ingestion
> and amortised across every question; the generative planner is charged on
> every one of them. So the typed-selection swap is the change that compounds
> with query volume, and the points the agentic architecture bought are the
> ones being paid for on every single request. The number to put next to the
> 99% is what share of real questions falls outside the typed schema — those
> 100 were enumerated in advance, and the planner's value lives in the ones
> you did not write down.

Both halves are testable on Round 2's data, and neither had been tested.

### What is paid once

| one-time, at ingestion | model calls |
|---|---|
| parsing the corpus into records | 0 — deterministic |
| 16,377 chunk embeddings | 0 — on-device BGE, `EMBED_PROVIDER=local` |
| schema, 32 queries, 30,800 vertices, 48,900 edges | 0 |
| claim extraction from the 39 source records | **39**, and the cache ships in the repository (`data/results/r2_claims_cache.json`, 39 entries, 96 claims) |

So a judge rebuilding this graph from a clean clone spends **zero model calls
on ingestion**. The amortised term the criticism assumes is real in Round 1
and is approximately nil here.

### What is paid every time

Measured across all 100 answered questions, from the traces in the submitted
files:

| stage | calls/q | tokens/q | share of tokens | ms/q | share of latency |
|---|---|---|---|---|---|
| `llm_answer` (compose) | 1.10 | 7,404 | 72.3% | 9,704 | 47.4% |
| **`plan` (the generative planner)** | **1.00** | **1,914** | **18.7%** | **8,450** | **41.3%** |
| `select_*` (source, series, nation) | 0.32 | 918 | 8.9% | 1,971 | 9.6% |
| every TigerGraph query | 8.6 | 0 | 0% | 319 | 1.6% |

The criticism is **correct, and larger than it was stated**. The generative
planner runs on every question, costs a fifth of the tokens and **41% of the
wall clock**, and the graph it plans over is nearly free — 319ms a question
across 8.6 installed queries, 1.6% of the time. The expensive part of this
system is not the database. It is the two model calls wrapped around it.

Round 1 measured that the planner can be replaced by typed selection at
unchanged accuracy (13s -> 1.7s, zero generation calls). **That swap has not
been measured on Round 2's corpus and nothing here claims it would hold** —
Round 2's questions carry a status judgement that Round 1's did not, and that
judgement is made in the composer, not the planner. What can be said is the
size of the prize: removing the plan call removes 18.7% of the tokens and
41.3% of the latency, and the number to beat is 49/50 statuses.

### What share of questions falls outside the typed schema

Round 2 answers the harder half of the criticism better than Round 1 could,
because **the hidden 50 were not enumerated by us**. They were written by the
organisers, never seen before the run, and never used to shape a route.

| | public 50 | hidden 50 |
|---|---|---|
| `event_series` | 17 | 24 |
| `evidence` | 10 | 11 |
| `sport_games` | 9 | 4 |
| `athlete` | 5 | 4 |
| `film` | 4 | 2 |
| `repeat_champions` | 3 | 2 |
| `office` | 2 | 2 |
| `multi_medal_games` | 0 | 1 |
| **fell outside the schema** | **0** | **0** |

The honest reading, with two caveats stated rather than waited for. First, the
routes are broad — `event_series` takes 41 of the 100 and `evidence` is the
general claims route — so "0 outside the schema" means the planner always
found a route it could use, not that every route was a tight fit. Second,
these 100 questions come from one corpus with one shape; a question needing a
join this schema does not hold would have nowhere to land, and the system has
no measured behaviour for that case because no such question was asked.

What *is* measured: the schema covered 50 questions written by someone else,
with no fallback path taken, and the system's accuracy on the half it had seen
and the half it had not is close enough that the public figure is not obviously
flattered — 42 of the hidden 50 answered against 45 of the public 50, with the
same 2.42 model calls a question.
