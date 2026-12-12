"""Independent ground truth for the PairDual verification pack.

Nothing here imports from `pairdual/`.  That is the point: these modules are
what `pairdual/` is measured against, and an oracle that shares code -- or a
reading -- with the thing it checks tests nothing.

Every module is written from Section 3 of the text (the problem definition),
which is reproduced in the docstring of `cost_validity.py`, and each provides
TWO independent constructions of the same quantity so that the oracle itself can
be checked before it is used.  `crosscheck.py` runs them against each other.

Interfaces take plain data -- an adjacency mapping, lists of vertex ids -- so
that a caller can feed them a MovingAI instance, a hand-built grid, or a random
graph without any of them knowing about the others.
"""
