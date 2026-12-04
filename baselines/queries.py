"""The one GSQL query the GraphRAG baseline needs, installed beside the others.

The submitted agent's 32 queries are each shaped for a particular question
form -- medals by nation, an office chain, films with figures. Picking among
them is the agentic step, so a non-agentic GraphRAG cannot use them without
becoming the thing it is supposed to be a baseline for.

What it needs instead is the plain "local search" move from the GraphRAG
literature: anchor on the entities the retrieved documents describe, then take
one hop out and serialise whatever is there. That is this query. It reads the
same graph, through the same connection, and it is installed on its own
(`INSTALL QUERY baseline_hop`, not `ALL`) so the submitted 32 are not
recompiled -- a reinstall of all of them takes 5m26s and would change nothing.

It lives here rather than in src/r2/queries.py for the reason in __init__.py.
"""
from __future__ import annotations

import os

GRAPH = os.environ.get("TG_GRAPHNAME", "r2")

BASELINE_HOP = f"""
CREATE OR REPLACE QUERY baseline_hop(SET<VERTEX<Document>> docs) FOR GRAPH {GRAPH} SYNTAX v3 {{
  /* One hop out from the entities the given documents describe.
     No question text reaches this query -- it sees documents and nothing
     else -- so the expansion is fixed, which is what makes it a baseline.

     Every step after the first chains from the previous vertex set
     (FROM Ev:e -(...)-) rather than filtering with `WHERE e IN Ev`, because
     SYNTAX v3 rejects the second form: "the query specifies V2 syntax but
     uses V1 here". Reverse traversals use -(<EDGE:alias)-, the same idiom
     the submitted queries use. */
  SetAccum<STRING> @@facts;

  Ev = SELECT e FROM Document:d -(DESCRIBES_EVENT>:x)- OlympicEvent:e WHERE d IN docs
       ACCUM @@facts += (e.event_id + " | is | " + e.title
                         + " | sport=" + e.sport_key + " year=" + to_string(e.games_year)
                         + " season=" + e.season + " venue=" + e.venue
                         + " competitors=" + to_string(e.competitors)
                         + " nations=" + to_string(e.nations)
                         + " teams=" + to_string(e.teams)
                         + " dates=" + e.date_text);

  A = SELECT e FROM Ev:e -(<WON:w)- Athlete:a
      ACCUM @@facts += (a.name + " | won " + w.medal + " (rank "
                        + to_string(w.rank) + ", " + w.noc + ") | "
                        + e.event_name + " " + to_string(e.games_year));

  N = SELECT e FROM Ev:e -(<MEDAL_FOR:m)- Nation:n
      ACCUM @@facts += (n.noc + " | " + m.medal + " via " + m.recipient + " | "
                        + e.event_name + " " + to_string(e.games_year));

  G = SELECT e FROM Ev:e -(IN_GAMES>:i)- Games:g
      ACCUM @@facts += (e.event_id + " | at games | " + to_string(g.year) + " " + g.season);

  S = SELECT e FROM Ev:e -(IN_SPORT>:i)- Sport:s
      ACCUM @@facts += (e.event_id + " | in sport | " + s.name);

  V = SELECT e FROM Ev:e -(HELD_AT>:h)- Venue:v
      ACCUM @@facts += (e.event_id + " | held at | " + v.name);

  SE = SELECT e FROM Ev:e -(INSTANCE_OF>:io)- EventSeries:se
       ACCUM @@facts += (e.event_id + " | edition of | " + se.event_name
                         + " (" + se.series_key + ")");

  PV = SELECT e FROM Ev:e -(PREV_EDITION>:pe)- OlympicEvent:p
       ACCUM @@facts += (e.event_id + " | previous edition | " + p.event_id);

  Fi = SELECT f FROM Document:d -(DESCRIBES_FILM>:x)- Film:f WHERE d IN docs
       ACCUM @@facts += (f.title + " | film | year=" + to_string(f.year)
                         + " released=" + f.released
                         + " budget=" + to_string(f.budget) + " " + f.budget_currency
                         + " gross=" + to_string(f.gross) + " " + f.gross_currency);

  DI = SELECT f FROM Fi:f -(<DIRECTED_FILM:df)- Person:p
       ACCUM @@facts += (p.name + " | directed | " + f.title);

  Pe = SELECT p FROM Document:d -(DESCRIBES_PERSON>:x)- Person:p WHERE d IN docs
       ACCUM @@facts += (p.name + " | person | kind=" + p.kind + " party=" + p.party);

  OF = SELECT p FROM Pe:p -(HELD_OFFICE>:h)- Office:o
       ACCUM @@facts += (p.name + " | held office | " + o.name
                         + " | " + h.term_start + " to " + h.term_end
                         + " | predecessor=" + h.predecessor
                         + " successor=" + h.successor);

  C = SELECT c FROM Ev:e -(<ABOUT_EVENT:ab)- Claim:c;
  SR = SELECT s FROM C:c -(ASSERTED_BY>:b)- SourceRecord:s;

  PRINT @@facts AS facts;
  PRINT C;
  PRINT SR;
}}
"""


def install(conn, verbose: bool = True) -> None:
    from src.r2.schema import apply
    apply(conn, f"USE GRAPH {GRAPH}\n" + BASELINE_HOP, "query baseline_hop")
    out = conn.gsql(f"USE GRAPH {GRAPH}\nINSTALL QUERY baseline_hop")
    if verbose:
        print(out)


if __name__ == "__main__":
    from src.r2.conn import get_connection
    install(get_connection())
