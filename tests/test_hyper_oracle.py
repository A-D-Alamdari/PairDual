"""V-HY: `pairdual.hyper` against an exhaustive H(C) oracle and against `cover`.

Seven checks, derived from the hypergraph definition (sections 1.1
to 1.3) and from nothing else; it is independent of
`pairdual/hyper.py`

  V-HY-1 normalize   the canonical row form of the method definition, against an independent
                     re-derivation -- and NOT vacuously: the inputs are
                     scrambled, so a `normalize_rows` that returned its argument
                     fails every case
  V-HY-2 the program `hyper_bound` against exhaustive enumeration of the box.
                     Valid ALWAYS (value <= H), exact when the search closes.
                     This is the check the module exists to pass.
  V-HY-3 disjoint    `disjoint_family_bound` <= H, equal to an independent
                     greedy, and independent of the order the rows arrived in
  V-HY-4 identity    the method definition: on REAL edge sets, `hyper_bound` on |S| = 2 rows
                     equals `cover.ewmvc_bound` in value and in method, at every
                     node limit, and `hyper_bnb_partial`'s `info` matches
                     `cover.bnb_partial`'s
  V-HY-5 monotonic   adding rows or raising weights can only raise H, on real
                     pair sets and real triples
  V-HY-6 failures    |S| = 1, empty families, zero weights, `too many edges`
  V-HY-7 purity      the method definition's prohibition, enforced on the syntax tree:
                     `hyper.py` may import `N_COVER_DEFAULT` from `cover` and
                     nothing else, and may not special-case `len(S) == 2`
  V-HY-8 LP failure  a node whose LP cannot be SOLVED (as against one proved
                     infeasible) must stay in Q, or Equation (13) minimizes over
                     too small a set and can report a value ABOVE the optimum.
                     Injected, in both `hyper` and `cover`, and checked against
                     the exact optimum -- together with a run in which the failure is
                     MISLABELLED infeasible, which must fail where the
                     implementation passes

Ground truth for V-HY-1, 2, 3, 5 and 6 is `verify/oracles/hyper_h.py`, which
shares no code with `pairdual/` and which agrees with
`verify/oracles/ewmvc.py` on every |S| = 2 family it was checked against.
Synthetic row families are used there because exhaustive enumeration is the
oracle and only small boxes can be enumerated; V-HY-4 and V-HY-5 run on real
instances, and the real sample deliberately includes a congested one.
"""
from __future__ import annotations

import ast
import contextlib
import itertools
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

from pairdual import cover                                    # noqa: E402
from tests import _realdata as rd                             # noqa: E402
from verify.oracles import hyper_h as HO                      # noqa: E402

try:
    from pairdual import hyper
    _IMPORT_ERROR = None
except Exception as exc:                                      # pragma: no cover
    hyper = None
    _IMPORT_ERROR = f"{type(exc).__name__}: {exc}"


# The pair sets the identity and monotonicity checks run on.  The first three
# are the cheapest instances in results/main.dual.csv (about 0.01 s of dual work
# each); `random-32-32-20` at k = 409 is NOT cheap and is not sparse -- it is
# one of the most congested instances in the stored campaign, with roughly 800
# positive pairs and several pairs truncated at the node limit, so the branch
# and bound has something to do.  Testing only the first three would be
# sampling where the property is easiest.
REAL_SMALL = [("maze-32-32-2", 1, 13), ("room-32-32-4", 4, 14),
              ("random-32-32-20", 2, 16)]
REAL_CONGESTED = [("random-32-32-20", 8, 409)]


def _require():
    assert hyper is not None, (
        "pairdual/hyper.py must exist and import cleanly; import failed with "
        f"{_IMPORT_ERROR}")


# --------------------------------------------------------------------------
# synthetic row families.  Exhaustive enumeration is the oracle, so the boxes
# must stay small; every shape the method definition and 1.2 name is generated on purpose.

def _families(seed=17, n=420):
    """Row families covering every shape the method definition mentions.

    Sizes 1 through 4, heavy overlap, nesting, duplicate sets with different
    weights, non-positive weights, unsorted and repeated agent indices.
    """
    rng = random.Random(seed)
    out = []
    for t in range(n):
        k = rng.randint(1, 7)
        m = rng.randint(1, 10)
        rows = []
        for _ in range(m):
            shape = rng.random()
            if shape < 0.15:
                size = 1
            elif shape < 0.55:
                size = 2
            elif shape < 0.85:
                size = 3
            else:
                size = 4
            size = min(size, k)
            S = rng.sample(range(k), size)
            if rng.random() < 0.15:            # repeated index, unsorted input
                S = S + [S[0]]
            rng.shuffle(S)
            w = rng.randint(0, 4) if rng.random() > 0.1 else rng.randint(-2, 0)
            rows.append((w, S))
        # nested rows: a set and a superset of it, both weighted
        if rng.random() < 0.35 and k >= 3:
            base = rng.sample(range(k), 2)
            rows.append((rng.randint(1, 4), list(base)))
            rows.append((rng.randint(1, 4), base + [rng.choice(
                [a for a in range(k) if a not in base])]))
        # a duplicate set carrying two different weights
        if rng.random() < 0.35 and rows:
            w0, S0 = rows[rng.randrange(len(rows))]
            rows.append((rng.randint(1, 4), list(S0)))
        rng.shuffle(rows)
        out.append(rows)
    return out


# --------------------------------------------------------------------------
# V-HY-1

def v_normalize(seed=17):
    """The canonical form of the method definition, re-derived independently."""
    _require()
    bad = []
    changed = 0
    checked = 0
    for rows in _families(seed=seed, n=200):
        got = hyper.normalize_rows(rows)
        want = HO.normalize(rows)
        checked += 1
        if list(got) != want:
            bad.append({"rows": rows[:4], "got": list(got)[:4], "want": want[:4]})
            continue
        if [tuple(r) for r in rows] != [tuple(r) for r in got]:
            changed += 1
        for w, S in got:
            if not isinstance(w, int) or isinstance(w, bool):
                bad.append({"rows": rows[:4], "why": f"w is {type(w).__name__}"})
            if not isinstance(S, tuple):
                bad.append({"rows": rows[:4], "why": f"S is {type(S).__name__}"})
            elif (list(S) != sorted(set(S)) or len(S) < 1
                  or any(not isinstance(a, int) for a in S)):
                bad.append({"rows": rows[:4], "why": f"S not canonical: {S}"})
            if w <= 0:
                bad.append({"rows": rows[:4], "why": f"non-positive weight kept: {w}"})
    return {"checked": checked, "changed": changed, "bad": bad}


# --------------------------------------------------------------------------
# V-HY-2 -- the check the module exists to pass

def v_program(seed=23, n=420):
    """`hyper_bound` against exhaustive enumeration of prod_i [0, M_i].

    Two assertions, and they are different:

      validity   value <= H(C) always.  If this fails, L is not admissible and
                 the whole probe is unsound.
      exactness  value == H(C) whenever the method says the search closed
                 (`bnb_exhausted`).  A closed search has proved optimality, so
                 anything but equality is a wrong answer, not a weak one.

    Also recorded: whether the sample can tell `hyper_bound` apart from the
    plausible wrong implementations.  A test every one of them would also pass
    is not a test.
    """
    _require()
    violations, inexact, rows_seen = [], [], 0
    closed = 0
    # distinguishers: (name, f(rows) -> int).  At least one family must separate
    # `hyper_bound` from each of these, or the check is vacuous.
    wrongs = {
        "zero": lambda rs: 0,
        "max_weight": lambda rs: max((w for w, _ in HO.normalize(rs)), default=0),
        "sum_weights": lambda rs: sum(w for w, _ in HO.normalize(rs)),
        "n_rows": lambda rs: len(HO.normalize(rs)),
        "disjoint_only": HO.disjoint_greedy,
    }
    separated = {name: 0 for name in wrongs}

    for rows in _families(seed=seed, n=n):
        if HO.box_size(rows) > 400_000:
            continue
        rows_seen += 1
        exact = HO.h_exact(rows)
        val, method = hyper.hyper_bound(rows, node_limit=200000)
        if val is None or val > exact:
            violations.append({"rows": HO.normalize(rows), "value": val,
                               "H": exact, "method": method})
            continue
        if method == "bnb_exhausted":
            closed += 1
            if val != exact:
                inexact.append({"rows": HO.normalize(rows), "value": val,
                                "H": exact, "method": method})
        for name, fn in wrongs.items():
            if fn(rows) != val:
                separated[name] += 1
    return {"families": rows_seen, "closed": closed, "violations": violations,
            "inexact": inexact, "separated": separated}


# --------------------------------------------------------------------------
# V-HY-3

def v_disjoint(seed=31, n=300):
    _require()
    bad_value, not_lower, order_dependent = [], [], []
    for rows in _families(seed=seed, n=n):
        if HO.box_size(rows) > 400_000:
            continue
        got = hyper.disjoint_family_bound(rows)
        want = HO.disjoint_greedy(rows)
        if got != want:
            bad_value.append({"rows": HO.normalize(rows), "got": got, "want": want})
        exact = HO.h_exact(rows)
        if got > exact:
            not_lower.append({"rows": HO.normalize(rows), "got": got, "H": exact})
        rng = random.Random(seed + 1)
        for _ in range(3):
            shuffled = list(rows)
            rng.shuffle(shuffled)
            if hyper.disjoint_family_bound(shuffled) != got:
                order_dependent.append({"rows": HO.normalize(rows), "got": got})
                break
    return {"bad_value": bad_value, "not_lower": not_lower,
            "order_dependent": order_dependent}


# --------------------------------------------------------------------------
# V-HY-4 -- the method definition, on real edge sets

NODE_LIMITS = (0, 1, 2, 5, 40, 500, 5000, None)

# `seconds` is a wall clock and cannot be compared between two runs.  `z_inc` is
# excluded from the EQUALITY comparison for a reason established by measurement,
# not by assumption -- see `v_identity`'s docstring -- and is checked instead by
# the stronger test that it is a legitimate incumbent.
INFO_TIMING = ("seconds",)
INFO_VERTEX_DEPENDENT = ("z_inc",)


def v_identity(instances=None):
    """`hyper_bound` on |S| = 2 rows must BE `cover.ewmvc_bound`.

    Value identical; method identical except that `matching` becomes
    `disjoint`.  Run at eight node limits, from 0 -- which stops the search at
    the root and forces Equation (13)'s open term to carry the answer -- up to
    the default.

    **On `info`, and on one difference that is required rather than forbidden.**
    the method definition states the identity for the VALUE and the METHOD, and the method definition asks
    for "the same `info` dictionary with exactly the keys `cover.bnb_partial`
    returns".  Three things are checked here, and the middle one is the strong
    one:

      keys        the key sets are identical, which is what the method definition asks for.
      node for node   `cover.bnb_partial` is ALSO run on the same edges put into
                  the canonical `(-w, S)` order that the method definition mandates, and the
                  whole `info` dictionary must then match, `z_inc` included.
                  This pins the generalization to `cover` node for node instead
                  of merely agreeing about the answer.
      incumbent   `z_inc` must be at least the proved optimum of the same
                  program.  An incumbent below the optimum is infeasible, and
                  Equation (13) would then report a lower bound ABOVE C*.

    `z_inc` is NOT required to equal the value `cover.bnb_partial` returns on
    the edges in arrival order, because the method definition requires `normalize_rows` to
    reorder the rows by `(-w, S)` and every other function to call it first.  A
    different constraint order makes HiGHS return a different -- equally optimal
    -- vertex of the same LP, whose ceiling is a different but equally feasible
    incumbent.  Measured on `random-32-32-20` scenario 8 at k = 409: `cover` on
    the arrival order reports z_inc = 376, `cover` on the canonical order
    reports 375, and so does `hyper`, while `lambda` is 366 in all three at
    node_limit 0 and the proved optimum is 368.  Demanding 376 of `hyper` would
    be demanding that it disobey the method definition.
    """
    _require()
    if not rd.have_data():
        return {"skipped": "data/maps_raw is absent"}
    jobs = instances if instances is not None else REAL_SMALL + REAL_CONGESTED
    mismatched_value, mismatched_method = [], []
    mismatched_info, bad_incumbent = [], []
    z_inc_differs = 0
    checked = 0
    covered = []
    for map_name, scen, k in jobs:
        edges, _res = rd.pair_edges(map_name, scen, k)
        edges = [tuple(int(x) for x in e) for e in edges]
        rows = [(w, (i, j)) for w, i, j in edges]
        # the canonical order the method definition mandates, built by the oracle, not by hyper
        canon = [(w, S[0], S[1]) for w, S in HO.normalize(rows)]
        optimum, opt_method = cover.bnb_bound(edges)
        covered.append({"map": map_name, "scen": scen, "k": k, "edges": len(edges),
                        "optimum": optimum, "optimum_method": opt_method})
        for nl in NODE_LIMITS:
            checked += 1
            cv, cm = cover.ewmvc_bound(edges, node_limit=nl)
            hv, hm = hyper.hyper_bound(rows, node_limit=nl)
            want = "disjoint" if cm == "matching" else cm
            if cv != hv:
                mismatched_value.append({"map": map_name, "k": k, "node_limit": nl,
                                         "cover": cv, "hyper": hv})
            if want != hm:
                mismatched_method.append({"map": map_name, "k": k, "node_limit": nl,
                                          "cover": cm, "hyper": hm})
            n = nl if nl is not None else cover.N_COVER_DEFAULT
            cl, ci = cover.bnb_partial(edges, node_limit=n)
            kl, ki = cover.bnb_partial(canon, node_limit=n)
            hl, hi = hyper.hyper_bnb_partial(rows, node_limit=n)
            tag = {"map": map_name, "k": k, "node_limit": nl}
            if set(ci) != set(hi):
                mismatched_info.append({
                    **tag, "why": "info key sets differ",
                    "keys_only_in_cover": sorted(set(ci) - set(hi)),
                    "keys_only_in_hyper": sorted(set(hi) - set(ci))})
                continue
            if cl != hl:
                mismatched_info.append({**tag, "why": "lambda differs",
                                        "cover": cl, "hyper": hl})
            # node for node against cover fed the SAME canonical order
            differing = {key: (ki[key], hi[key]) for key in ki
                         if key not in INFO_TIMING and ki[key] != hi.get(key)}
            if kl != hl or differing:
                mismatched_info.append({
                    **tag, "why": "differs from cover.bnb_partial on the same rows "
                                  "in the canonical (-w, S) order",
                    "lambda": (kl, hl), "differing": differing})
            if ci.get("z_inc") != hi.get("z_inc"):
                z_inc_differs += 1
            if optimum is not None and hi.get("z_inc") is not None \
                    and hi["z_inc"] < optimum:
                bad_incumbent.append({
                    **tag, "z_inc": hi["z_inc"], "proved_optimum": optimum,
                    "why": "the incumbent is below the optimum, so it is infeasible "
                           "and Equation (13) can report a bound above C*"})
    return {"checked": checked, "instances": covered,
            "value": mismatched_value, "method": mismatched_method,
            "info": mismatched_info, "bad_incumbent": bad_incumbent,
            "z_inc_differs": z_inc_differs}


# --------------------------------------------------------------------------
# V-HY-5 -- monotonicity

def v_monotone_exact(seed=41, n=260):
    """H(C) itself: adding a row, or raising a weight, cannot lower it."""
    _require()
    rng = random.Random(seed)
    bad = []
    pairs_checked = 0
    for rows in _families(seed=seed, n=n):
        if HO.box_size(rows) > 200_000:
            continue
        base = HO.normalize(rows)
        if not base:
            continue
        k = max(a for _w, S in base for a in S) + 1
        extra = (rng.randint(1, 4),
                 tuple(sorted(rng.sample(range(k + 1), min(3, k + 1)))))
        bigger = base + [extra]
        if HO.box_size(bigger) > 400_000:
            continue
        pairs_checked += 1
        hb, hg = HO.h_exact(base), HO.h_exact(bigger)
        if hg < hb:
            bad.append({"why": "adding a row lowered H", "base": base,
                        "extra": extra, "H_base": hb, "H_big": hg})
        heavier = [(w + 1, S) for w, S in base]
        if HO.box_size(heavier) <= 400_000:
            hh = HO.h_exact(heavier)
            if hh < hb:
                bad.append({"why": "raising every weight lowered H", "base": base,
                            "H_base": hb, "H_heavy": hh})
    return {"checked": pairs_checked, "bad": bad}


def v_monotone_real(instances=None, n_triples=60, group_node_limit=2000):
    """The same, on real pair rows plus real triple rows.

    The comparison is asserted where both solves report `bnb_exhausted`, since
    both values are then the exact optimum of their programs and monotonicity is
    a theorem about those optima.  This is not a convenience: `hyper_bound` is a
    LOWER bound, and a truncated lower bound has no reason to be monotone.  How
    often the search closed is reported, so a check that closed on nothing would
    be visible rather than silently vacuous.
    """
    _require()
    if not rd.have_data():
        return {"skipped": "data/maps_raw is absent"}
    jobs = instances if instances is not None else REAL_SMALL + REAL_CONGESTED
    rows_out, bad = [], []
    for map_name, scen, k in jobs:
        edges, _res = rd.pair_edges(map_name, scen, k)
        rows_pairs = [(int(w), (int(i), int(j))) for w, i, j in edges]
        triples = _real_triples(map_name, scen, k, n_triples, group_node_limit)
        rows_all = rows_pairs + [(w, S) for S, w in triples if w > 0]
        hp, mp_ = hyper.hyper_bound(rows_pairs, node_limit=100000)
        ha, ma = hyper.hyper_bound(rows_all, node_limit=100000)
        rows_out.append({"map": map_name, "k": k, "n_pairs": len(rows_pairs),
                         "n_triples": len(rows_all) - len(rows_pairs),
                         "h_pairs": hp, "h_pairs_method": mp_,
                         "h_all": ha, "h_all_method": ma,
                         "both_closed": mp_ == ma == "bnb_exhausted"})
        if mp_ == ma == "bnb_exhausted" and ha < hp:
            bad.append(rows_out[-1])
    return {"rows": rows_out, "bad": bad}


def _real_triples(map_name, scen, k, n_triples, group_node_limit):
    """Delta-hat for a deterministic set of real triples, via `evaluate_groups`.

    Selected here, not by `pairdual.hotspot`: this validator is about H, and a
    family of triples is a family of triples whoever chose it.  The rule is the
    heaviest agents of the pair set, which puts the groups where the instance
    actually interacts.
    """
    from pairdual.bound import evaluate_groups

    grid, dist, _s, _g, paths = rd.instance(map_name, scen, k)
    edges, _res = rd.pair_edges(map_name, scen, k)
    load = {}
    for w, i, j in edges:
        load[i] = load.get(i, 0) + w
        load[j] = load.get(j, 0) + w
    hot = sorted(load, key=lambda a: (-load[a], a))[:12]
    groups = [list(c) for c in itertools.combinations(sorted(hot), 3)][:n_triples]
    if not groups:
        return []
    res = evaluate_groups(grid, dist, paths, groups,
                          node_limit=group_node_limit, processes=1)
    return [(tuple(sorted(C)), int(d)) for C, d, _st, _e in res]


# --------------------------------------------------------------------------
# V-HY-6 -- the failure modes the method definition names

def v_failure_modes():
    _require()
    out = {}
    problems = []

    empty_value, empty_method = hyper.hyper_bound([])
    out["empty"] = (empty_value, empty_method)
    if (empty_value, empty_method) != (0, "empty"):
        problems.append(f"hyper_bound([]) = {(empty_value, empty_method)}, want (0, 'empty')")

    zeros = [(0, (0, 1)), (-4, (2, 3, 4)), (0, (5,))]
    out["all_non_positive"] = hyper.hyper_bound(zeros)
    if out["all_non_positive"] != (0, "empty"):
        problems.append(
            f"a family whose every weight is <= 0 is empty after normalization; "
            f"hyper_bound returned {out['all_non_positive']}")

    # |S| = 1: the constraint is x_i >= w on its own, so H is at least w, and a
    # singleton overlapping a pair must not be double counted.
    singles = [
        ([(3, (0,))], 3),
        ([(3, (0,)), (2, (0, 1))], 3),
        ([(3, (0,)), (5, (0, 1))], 5),
        ([(3, (0,)), (2, (1,)), (4, (0, 1))], 5),
        ([(2, (0,)), (2, (1,)), (2, (2,))], 6),
    ]
    out["singletons"] = []
    for rows, want in singles:
        got, method = hyper.hyper_bound(rows, node_limit=100000)
        exact = HO.h_exact(rows)
        out["singletons"].append({"rows": rows, "value": got, "method": method,
                                  "H": exact, "hand": want})
        if exact != want:
            problems.append(f"oracle disagrees with the hand value on {rows}: "
                            f"{exact} != {want}")
        if got > exact:
            problems.append(f"hyper_bound({rows}) = {got} exceeds H = {exact}")
        if method == "bnb_exhausted" and got != exact:
            problems.append(f"hyper_bound({rows}) closed at {got}, H = {exact}")

    # `too many edges`: the same string cover uses, and the same fallback.
    many = [(1 + (t % 4), (t, t + 1, t + 2)) for t in range(0, 60, 3)]
    val, method = hyper.hyper_bnb_bound(many, max_rows=5)
    out["too_many_bnb"] = (val, method)
    if (val, method) != (None, "too many edges"):
        problems.append(f"hyper_bnb_bound over max_rows returned {(val, method)}, "
                        f"want (None, 'too many edges')")
    val2, method2 = hyper.hyper_bound(many, max_rows=5)
    want2 = hyper.disjoint_family_bound(many)
    out["too_many_bound"] = (val2, method2)
    if (val2, method2) != (want2, "disjoint"):
        problems.append(f"hyper_bound over max_rows returned {(val2, method2)}, "
                        f"want {(want2, 'disjoint')}")
    lam, info = hyper.hyper_bnb_partial(many, max_rows=5)
    out["too_many_info"] = (lam, info.get("stopped"))
    if lam is not None or info.get("stopped") != "too many edges":
        problems.append(f"hyper_bnb_partial over max_rows: {(lam, info)}")
    # and the fallback is not vacuous -- it must be a real bound, not zero
    if want2 <= 0:
        problems.append("the too-many-rows fallback returned 0; the check proves nothing")

    return {"out": out, "problems": problems}


# --------------------------------------------------------------------------
# V-HY-7 -- the method definition's prohibition, on the syntax tree

FORBIDDEN = ("ewmvc_bound", "bnb_bound", "bnb_partial", "_model", "_lp_bound",
             "greedy_matching_bound")


def v_purity():
    """`hyper.py` may take `N_COVER_DEFAULT` from `cover` and nothing else.

    Read as a syntax tree, never by eye: this validator must stay independent of the module and
    must not become a paraphrase of it.

    the method definition forbids `hyper.py` DEPENDING on `cover`'s routines.  It does not
    forbid `hyper.py` having routines of its own with the same names -- the method definition
    in fact requires it to have them, since it asks for "the same LP relaxation
    over a box".  So a bare `_model` or `_lp_bound` is a violation only when the
    name is not bound in this module and could therefore only have come from an
    import.  The identity of the resulting objects is checked at runtime too:
    that catches a dependency that no amount of syntax reading would, such as a
    name rebound after import.
    """
    path = os.path.join(ROOT, "pairdual", "hyper.py")
    if not os.path.exists(path):
        return {"problems": [f"{path} does not exist"], "imported": [],
                "special": [], "defined_locally": []}
    with open(path) as fh:
        tree = ast.parse(fh.read(), filename=path)

    problems, imported, special = [], [], []
    cover_aliases = set()
    local = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            local.add(node.name)
        elif isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name):
                    local.add(tgt.id)
        elif isinstance(node, ast.ImportFrom) and node.module and "cover" in node.module:
            for alias in node.names:
                imported.append(alias.name)
                if alias.name != "N_COVER_DEFAULT":
                    problems.append(
                        f"imports {alias.name} from {node.module}; the method definition permits "
                        f"only N_COVER_DEFAULT")
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.endswith("cover"):
                    cover_aliases.add(alias.asname or alias.name.split(".")[-1])
                    imported.append(alias.name)

    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr in FORBIDDEN:
            base = node.value
            if isinstance(base, ast.Name) and base.id in cover_aliases:
                problems.append(f"calls {base.id}.{node.attr}; the method definition forbids it")
        if isinstance(node, ast.Name) and node.id in FORBIDDEN and node.id not in local:
            problems.append(
                f"references {node.id}, which this module does not define, so it "
                f"can only have come from cover; the method definition forbids that")
        # "must not special-case len(S) == 2"
        if isinstance(node, ast.Compare) and isinstance(node.left, ast.Call):
            fn = node.left.func
            if isinstance(fn, ast.Name) and fn.id == "len":
                for op, cmp_ in zip(node.ops, node.comparators):
                    if (isinstance(op, (ast.Eq, ast.NotEq))
                            and isinstance(cmp_, ast.Constant) and cmp_.value == 2):
                        special.append(f"line {node.lineno}: len(...) compared to 2")
    problems.extend(special)

    # Runtime identity: nothing hyper exposes may BE one of cover's routines.
    if hyper is not None:
        for name in FORBIDDEN:
            mine = getattr(hyper, name, None)
            theirs = getattr(cover, name, None)
            if mine is not None and theirs is not None and mine is theirs:
                problems.append(f"hyper.{name} is cover.{name}, the same object")
        for name in ("normalize_rows", "disjoint_family_bound", "hyper_bnb_partial",
                     "hyper_bnb_bound", "hyper_bound"):
            fn = getattr(hyper, name, None)
            if fn is None:
                problems.append(f"hyper.{name} is missing; the method definition names it")
            elif getattr(fn, "__module__", None) != "pairdual.hyper":
                problems.append(f"hyper.{name} is defined in "
                                f"{getattr(fn, '__module__', '?')}, not pairdual.hyper")
    return {"problems": problems, "imported": sorted(set(imported)),
            "special": special, "defined_locally": sorted(local & set(FORBIDDEN))}


# --------------------------------------------------------------------------
# V-HY-8 -- the LP-failure branch, in `hyper` and in `cover`
#
# `_lp_bound` returns `(objective, x, status)`.  `linprog` reports `success =
# False` for four different things, and only status 2 -- the box appears
# INFEASIBLE -- licenses the caller to drop the node.  A node dropped for
# status 1 or 4 leaves Q, so `min_open` no longer bounds it, and Equation (13)
# then minimizes over too small a set and can report a value ABOVE the true
# optimum.  That is inadmissible and it is not what Section 5 proves.
#
# Nothing in a normal run reaches that branch, so it is reached here on purpose.
#
# THE MISLABELLED CASE IS PRODUCED BY THE SAME HARNESS.  Injecting a numerical
# failure MISLABELLED as status 2 makes the caller prune the node, which is the
# wrong treatment of a failure that is not a proof of infeasibility.  So
# `status=4` exercises the correct handling (the node stays open) and
# `status=2` the mislabeled pruning, through one injection and one flag, with
# no second copy of the algorithm.


@contextlib.contextmanager
def _inject_lp_failures(module, status, every=2):
    """Fail every `every`-th NON-ROOT `_lp_bound` call with `status`.

    Deterministic: the choice is a function of the call index, not of a random
    draw, so the same family gives the same failures on every run and in every
    process.  The root call (index 0) is never failed -- a root failure returns
    `root infeasible` and never reaches the branch under test.

    The original is restored in a `finally`, so an assertion that fires inside
    the block cannot leave the module patched for the rest of the session.
    """
    real = module._lp_bound
    state = {"calls": 0, "injected": 0}

    def patched(A, w, lo, hi):
        idx = state["calls"]
        state["calls"] += 1
        if idx >= 1 and idx % every == 1:
            state["injected"] += 1
            return None, None, status
        return real(A, w, lo, hi)

    module._lp_bound = patched
    try:
        yield state
    finally:
        module._lp_bound = real


def _branching_families(seed=91, n=300, pairs_only=False):
    """Families whose LP relaxation is FRACTIONAL, so the search must branch.

    This generator exists because `_families` does not reach the branch under
    test.  A random small family almost always has an integral LP optimum: the
    root solves it, no child node is ever created, and `_lp_bound` is called
    once -- so no injected failure can land anywhere but the root, which is not
    the case of interest.  Measured: 14 of 400 `_families` reach a second LP
    call.

    An odd cycle of pairs with equal weight `w` has LP optimum `L*w/2`, which is
    not an integer for odd `L`, so the root is fractional and the search must
    branch.  That is the cheapest structure that reliably produces child nodes.
    A second disjoint cycle and an occasional triple are mixed in so the family
    is not one shape repeated.
    """
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        length = rng.choice([3, 5, 7])
        w = rng.randint(1, 4)
        rows = []
        for t in range(length):
            weight = w if rng.random() < 0.7 else rng.randint(1, 4)
            rows.append((weight, (t, (t + 1) % length)))
        if rng.random() < 0.5:
            base = length
            second = rng.choice([3, 5])
            w2 = rng.randint(1, 4)
            for t in range(second):
                rows.append((w2, (base + t, base + (t + 1) % second)))
        if not pairs_only and rng.random() < 0.5:
            k = max(a for _w, S in rows for a in S) + 1
            rows.append((rng.randint(1, 4), tuple(rng.sample(range(k), 3))))
        out.append([(weight, tuple(sorted(S))) for weight, S in rows])
    return out


def _pair_families(seed=71, n=300):
    """Edge lists for `cover.bnb_partial`, whose input is `(w, i, j)`."""
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        k = rng.randint(2, 7)
        m = rng.randint(1, 10)
        edges = []
        for _ in range(m):
            i, j = rng.sample(range(k), 2)
            edges.append((rng.randint(1, 4), min(i, j), max(i, j)))
        out.append(edges)
    return out


def v_lp_failures(seed=57, n=400, node_limit=100000):
    """Equation (13) must stay a LOWER bound when an LP cannot be solved.

    Four things are measured, for `hyper.hyper_bnb_partial` and for
    `cover.bnb_partial` alike:

      admissible   with failures injected, the returned value never exceeds the
                   exact optimum, which exhaustive enumeration supplies.
      honest       `proved_optimal` is False whenever a failure was absorbed.  A
                   search that swallowed a node it could not bound has proved
                   nothing, and letting the flag stay True would let a later change
                   quietly re-break this.
      counted      `n_lp_failures` equals the number of failures actually
                   injected, so a run can report them rather than hide them.
      separated    the mislabeled variant is run too, and must produce at
                   least one value above the optimum.  A test that the wrong
                   handling also passes is not a test of this.
    """
    _require()
    rows_out = []
    above_correct, above_mislabelled = [], []
    not_honest, miscounted = [], []
    fired = 0

    def _one(label, module, call, family, exact):
        nonlocal fired
        with _inject_lp_failures(module, 4) as good:
            lam_ok, info_ok = call(family)
        with _inject_lp_failures(module, 2) as bad:
            lam_bad, info_bad = call(family)
        if good["injected"] == 0:
            return None
        fired += 1
        rec = {"module": label, "family": family, "H": exact,
               "injected": good["injected"],
               "correct": lam_ok, "mislabeled": lam_bad,
               "n_lp_failures": info_ok.get("n_lp_failures"),
               "proved_optimal": info_ok.get("proved_optimal"),
               "n_open": info_ok.get("n_open"),
               "min_open": info_ok.get("min_open")}
        if lam_ok is not None and lam_ok > exact:
            above_correct.append(rec)
        if info_ok.get("n_lp_failures") != good["injected"]:
            miscounted.append(rec)
        if info_ok.get("n_lp_failures", 0) > 0 and info_ok.get("proved_optimal"):
            not_honest.append(rec)
        if lam_bad is not None and lam_bad > exact:
            above_mislabelled.append(rec)
        rows_out.append(rec)
        return rec

    hyper_families = (_families(seed=seed, n=n)
                      + _branching_families(seed=seed + 34, n=n))
    for family in hyper_families:
        if HO.box_size(family) > 200_000:
            continue
        exact = HO.h_exact(family)
        _one("hyper", hyper,
             lambda f: hyper.hyper_bnb_partial(f, node_limit=node_limit),
             family, exact)

    cover_families = (
        _pair_families(seed=seed + 14, n=n)
        + [[(w, S[0], S[1]) for w, S in fam]
           for fam in _branching_families(seed=seed + 56, n=n, pairs_only=True)])
    for edges in cover_families:
        family = [(w, (i, j)) for w, i, j in edges]
        if HO.box_size(family) > 200_000:
            continue
        exact = HO.h_exact(family)
        _one("cover", cover,
             lambda f: cover.bnb_partial(f, node_limit=node_limit),
             edges, exact)

    return {"rows": rows_out, "fired": fired,
            "above_correct": above_correct, "above_mislabelled": above_mislabelled,
            "not_honest": not_honest, "miscounted": miscounted}


def v_lp_injection_is_clean():
    """The injection must not leak, even when the body raises."""
    _require()
    before_h, before_c = hyper._lp_bound, cover._lp_bound
    try:
        with _inject_lp_failures(hyper, 4):
            raise RuntimeError("deliberate")
    except RuntimeError:
        pass
    with _inject_lp_failures(cover, 4):
        pass
    return {"hyper_restored": hyper._lp_bound is before_h,
            "cover_restored": cover._lp_bound is before_c}


# --------------------------------------------------------------------------
# pytest wrappers

def test_v_hy_1_normalize():
    r = v_normalize()
    print(f"   V-HY-1: {r['checked']} families normalized; {r['changed']} of them "
          f"changed shape (a normalize_rows that returned its input would fail "
          f"all {r['checked']})")
    assert r["changed"] >= 0.8 * r["checked"], (
        f"only {r['changed']}/{r['checked']} inputs were altered; the sample is "
        f"too close to canonical to prove anything")
    assert not r["bad"], r["bad"][:3]


def test_v_hy_2_program():
    r = v_program()
    print(f"   V-HY-2: {r['families']} row families against exhaustive H(C); "
          f"{r['closed']} closed the search; {len(r['violations'])} values above "
          f"H, {len(r['inexact'])} closed searches off the optimum")
    print(f"   V-HY-2 separation from wrong answers: " + ", ".join(
        f"{k}={v}" for k, v in sorted(r["separated"].items())))
    assert r["families"] >= 200, r["families"]
    assert not r["violations"], r["violations"][:3]
    assert not r["inexact"], r["inexact"][:3]
    assert r["closed"] >= 1, "no search closed; exactness was never tested"
    for name, n in r["separated"].items():
        assert n > 0, (f"no family separates hyper_bound from returning {name}; "
                       f"the check would pass for a wrong implementation")


def test_v_hy_3_disjoint():
    r = v_disjoint()
    print(f"   V-HY-3: {len(r['bad_value'])} disagreements with an independent "
          f"greedy, {len(r['not_lower'])} values above H, "
          f"{len(r['order_dependent'])} order-dependent")
    assert not r["bad_value"], r["bad_value"][:3]
    assert not r["not_lower"], r["not_lower"][:3]
    assert not r["order_dependent"], r["order_dependent"][:3]


def test_v_hy_4_identity():
    r = v_identity()
    if "skipped" in r:
        print(f"   V-HY-4 skipped: {r['skipped']}")
        return
    for o in r["instances"]:
        print(f"   V-HY-4 {o['map']} k={o['k']} scen={o['scen']}: "
              f"{o['edges']} real edges, optimum {o['optimum']} ({o['optimum_method']})")
    print(f"   V-HY-4: {r['checked']} (edge set x node limit) comparisons; "
          f"{len(r['value'])} value mismatches, {len(r['method'])} method "
          f"mismatches, {len(r['info'])} info mismatches, "
          f"{len(r['bad_incumbent'])} infeasible incumbents; z_inc differs from "
          f"cover-on-arrival-order in {r['z_inc_differs']} of {r['checked']} "
          f"(expected: the method definition reorders the rows -- see the docstring)")
    assert r["checked"] >= 24, r["checked"]
    assert any(o["edges"] > 100 for o in r["instances"]), \
        "no congested instance in the sample; the identity was tested only where it is easy"
    assert not r["value"], r["value"][:3]
    assert not r["method"], r["method"][:3]
    assert not r["info"], r["info"][:2]
    assert not r["bad_incumbent"], r["bad_incumbent"][:2]


def test_v_hy_5_monotone():
    r = v_monotone_exact()
    print(f"   V-HY-5a: {r['checked']} exact H comparisons under row addition "
          f"and weight increase; {len(r['bad'])} violations")
    assert r["checked"] >= 100, r["checked"]
    assert not r["bad"], r["bad"][:3]
    q = v_monotone_real()
    if "skipped" in q:
        print(f"   V-HY-5b skipped: {q['skipped']}")
        return
    for o in q["rows"]:
        print(f"   V-HY-5b {o['map']} k={o['k']}: h_pairs={o['h_pairs']} "
              f"({o['h_pairs_method']}) h_all={o['h_all']} ({o['h_all_method']}) "
              f"over {o['n_pairs']} pairs + {o['n_triples']} triples")
    closed = [o for o in q["rows"] if o["both_closed"]]
    assert closed, "no instance closed both searches; monotonicity was never asserted"
    assert not q["bad"], q["bad"]


def test_v_hy_6_failure_modes():
    r = v_failure_modes()
    print(f"   V-HY-6: empty={r['out']['empty']} "
          f"all_non_positive={r['out']['all_non_positive']} "
          f"too_many_bnb={r['out']['too_many_bnb']} "
          f"too_many_bound={r['out']['too_many_bound']}")
    for s in r["out"]["singletons"]:
        print(f"   V-HY-6 |S|=1 {s['rows']}: value={s['value']} ({s['method']}) "
              f"H={s['H']}")
    assert not r["problems"], r["problems"]


def test_v_hy_7_purity():
    r = v_purity()
    print(f"   V-HY-7: imports from cover = {r['imported']}; "
          f"defines its own {r['defined_locally']}; "
          f"{len(r['special'])} len(...)==2 special cases")
    assert r["imported"] == ["N_COVER_DEFAULT"], (
        f"the method definition permits exactly one dependency on cover; found {r['imported']}")
    assert not r["problems"], r["problems"]


def test_v_hy_8_lp_failures():
    clean = v_lp_injection_is_clean()
    assert clean["hyper_restored"], "the injection leaked out of hyper on an exception"
    assert clean["cover_restored"], "the injection leaked out of cover"
    r = v_lp_failures()
    by = {}
    for rec in r["rows"]:
        by.setdefault(rec["module"], []).append(rec)
    for mod, recs in sorted(by.items()):
        print(f"   V-HY-8 {mod}: {len(recs)} families reached the branch, "
              f"{sum(x['injected'] for x in recs)} LP failures injected; "
              f"{sum(1 for x in recs if not x['proved_optimal'])} report "
              f"proved_optimal=False")
    print(f"   V-HY-8 failure kept open: {len(r['above_correct'])} values above the exact "
          f"optimum; counted wrong on {len(r['miscounted'])}; "
          f"{len(r['not_honest'])} claim proved_optimal after absorbing a failure")
    print(f"   V-HY-8 mislabeled variant (the same failure reported as infeasible): "
          f"{len(r['above_mislabelled'])} of {r['fired']} families returned a value "
          f"ABOVE the optimum, which shows that the test can fail")
    assert r["fired"] >= 100, (
        f"only {r['fired']} families reached the LP-failure branch; the check is "
        f"too thin to mean anything")
    assert len(by) == 2, f"only {sorted(by)} was exercised; both modules must be"
    for mod, recs in sorted(by.items()):
        assert len(recs) >= 40, (
            f"{mod} reached the branch on only {len(recs)} families")
        assert any(x["module"] == mod for x in r["above_mislabelled"]), (
            f"the mislabeled variant never overshot in {mod}, so this test "
            f"cannot detect a wrong handling in {mod}")
    assert not r["above_correct"], r["above_correct"][:3]
    assert not r["not_honest"], r["not_honest"][:3]
    assert not r["miscounted"], r["miscounted"][:3]
    assert r["above_mislabelled"], (
        "the mislabeled variant returned an admissible value on every family, "
        "so this test cannot detect a wrong handling")


if __name__ == "__main__":
    for fn in (test_v_hy_1_normalize, test_v_hy_7_purity, test_v_hy_6_failure_modes,
               test_v_hy_3_disjoint, test_v_hy_2_program, test_v_hy_4_identity,
               test_v_hy_5_monotone, test_v_hy_8_lp_failures):
        fn()
    print("[V-HY] hyper: all checks pass")
