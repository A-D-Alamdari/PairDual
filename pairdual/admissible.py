"""Section 5's guarantee, in one place: SIC <= L, L <= U, L <= C*,
and the arithmetic ranges every derived column must lie in.

It lives in `pairdual/` rather than in `scripts/_harness.py` because
`pairdual/calibration.py` needs it too, and a package importing its own
runner harness would be the wrong direction.  `scripts/_harness.py` re-exports
both names, so every existing import keeps working.
"""
from __future__ import annotations


class AdmissibilityViolation(SystemExit):
    """A reported bound is not a lower bound.  Aborts the run."""


def assert_admissible(row, where=""):
    """SIC <= L, L <= U, and L <= C* -- checked wherever each is known.

    Section 3: L is admissible iff L <= C*(I), and Section 5's Eq. (sandwich)
    gives SIC(I) <= L <= C*(I) throughout a run.  Asserting only `L >= SIC` and
    `L <= U` does NOT imply `L <= C*` because U >= C*; a runner that records
    a BOUND_VIOLATION row and carries on is no better.

    This aborts.  A bound that is not a bound invalidates every number computed
    from it, so continuing to fill a CSV after one is observed produces a file
    whose rows cannot be told apart.
    """
    def num(key):
        v = row.get(key)
        if v in (None, ""):
            return None
        try:
            return int(float(v))
        except (TypeError, ValueError):
            return None

    sic, L, U, cstar = num("SIC"), num("L"), num("U"), num("C_star")
    tag = f" [{where}]" if where else ""
    if sic is not None and L is not None and L < sic:
        raise AdmissibilityViolation(
            f"ADMISSIBILITY VIOLATION{tag}: L={L} < SIC={sic}. Section 5 gives "
            f"SIC <= L. Aborting: every number derived from L is now suspect.")
    if L is not None and U is not None and L > U:
        raise AdmissibilityViolation(
            f"ADMISSIBILITY VIOLATION{tag}: L={L} > U={U}. A lower bound above a "
            f"realized plan cost is impossible. Aborting.")
    if L is not None and cstar is not None and cstar > 0 and L > cstar:
        raise AdmissibilityViolation(
            f"ADMISSIBILITY VIOLATION{tag}: L={L} > C*={cstar}. L is not a lower "
            f"bound on the optimum. Aborting.")
    return row


# ---------------------------------------------------------------- ranges
#
# WHAT IS POSSIBLE, NOT WHAT IS EXPECTED.  Each bound below is a consequence of
# a definition: rho_hat is in [0,1] because SIC <= L <= U; a completion rate and
# a fraction are in [0,1]; a duration cannot exceed the runner's own 7200 s cap;
# a count and a cost cannot be negative.
#
# The ceiling is bounded above by 1e4 and NOT by 1, deliberately: Section 6 says
# it exceeds any cover of the same weighted pair set, and `maze-32-32-2` reports
# 1.20.  A bound that encoded the expectation would have flagged a real result
# on the first map.  Congestion is bounded the same way -- `maze` at k=333
# reaches 2.93.
#
# This check lives beside `assert_admissible`, in `Sink.write`, so it reaches
# every row of every runner as it is written.
COLUMN_RANGE = {
    "rho_hat": (0.0, 1.0), "rho_hat_q1": (0.0, 1.0), "rho_hat_q3": (0.0, 1.0),
    "rho": (0.0, 1.0),
    "c": (0.0, 1e4), "c_q1": (0.0, 1e4), "c_q3": (0.0, 1e4),
    "gap_over_L": (0.0, 1e4), "ceiling": (0.0, 1e4),
    "ceiling_pairs": (0.0, 1e4), "gamma": (0.0, 1e4),
    "compl_dual": (0.0, 1.0), "compl_primal": (0.0, 1.0),
    "frac_node_limit": (0.0, 1.0),
    "seconds_dual": (0.0, 7200.0), "seconds_primal": (0.0, 7200.0),
    "L_minus_SIC": (0.0, 1e9), "U_minus_SIC": (0.0, 1e9),
    "SIC": (0.0, 1e9),
    "n_candidate_pairs": (0.0, 1e9), "n_evaluated": (0.0, 1e9),
    "n_instances": (0.0, 1e6), "n_dual_ok": (0.0, 1e6), "n_both_ok": (0.0, 1e6),
    "n_excluded_D0": (0.0, 1e6), "eecbs_lb": (0.0, 1e9),
    "this_paper_L": (0.0, 1e9), "mdd_bytes": (0.0, 1e12),
}


class RangeViolation(SystemExit):
    """A derived value is outside what its definition allows.  Aborts the run."""


def assert_ranges(row, where=""):
    """Every column of `row` that COLUMN_RANGE names must lie in its range.

    Absent, empty and unparseable values are skipped: a runner writes an empty
    cell for "not measured", and a row that failed carries partial values by
    design.  The caller decides whether a failed row is checked at all.
    """
    tag = f" [{where}]" if where else ""
    for col, (lo, hi) in COLUMN_RANGE.items():
        v = row.get(col)
        if v in (None, ""):
            continue
        try:
            x = float(v)
        except (TypeError, ValueError):
            continue
        if not (lo <= x <= hi):
            raise RangeViolation(
                f"RANGE VIOLATION{tag}: {col}={x} outside [{lo}, {hi}]. That "
                f"range is a consequence of the column's definition, so the "
                f"value cannot be right. Aborting before it reaches a table.")
    return row
