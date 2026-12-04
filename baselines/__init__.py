"""Basic RAG and GraphRAG baselines, for the Round 2 comparison.

This package imports the submitted system; nothing in the submitted system
imports it. That is deliberate and it is checked: the answering path under
`src/` is byte-identical to tag r2-submission, and adding a baseline must not
be the thing that breaks that claim.

    git diff --stat r2-submission src/ ':!src/r2/ui.py'    # still empty
"""
