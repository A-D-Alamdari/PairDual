"""V-HS: `pairdual.hotspot`, the two triple selectors of the method.

  V-HS-1 arrivals    `plan_arrivals` against Section 3's definition on REAL
                     stored plans, cross-checked against the `soc=` LaCAM3 wrote
                     into the same file, plus the ValueError the method definition demands
  V-HS-2 determinism the same arguments give the same list, in the same process
                     and in a fresh one, under three values of PYTHONHASHSEED
  V-HS-3 shape       sorted tuples of three distinct agents, at most n_triples
                     of them, no duplicates, none containing an agent with
                     w_i < min_delay, [] when fewer than three agents are busy
  V-HS-4 hotspot     `hotspot_triples` against an independent transcription of
                     steps 1 to 7 of the method definition
  V-HS-5 triangle    `triangle_triples`: every triple is a real triangle of F,
                     the order is (-score, triple), and on instances small
                     enough that the method definition's 600-edge cap cannot bind, the list
                     is compared element for element against an independent
                     enumeration
  V-HS-6 no F-rule   the method definition's prohibition: the beta_3 seed rule's condition
                     ("a seed must have no incident edge in F") must not
                     reappear.  `hotspot_triples` is not given F at all, which
                     is checked on the signature, and the agents it proposes are
                     measured for incidence in F -- under the beta_3 seed rule that
                     count would be zero by construction.

Real plans only.  `data/plans/<map>__scen<s>__k<k>.txt` is LaCAM3's own output:
a header of key=value lines and then one line per TIME STEP, so every agent's
row is padded to the common horizon, which is the shape the method definition describes.
Parsing is `verify/oracles/plans.py`, written for exactly this
purpose, and `tests/_realdata.py` refuses a plan whose header goals disagree
with the scenario file.

The sample runs from k = 20 up to k = 409 and k = 1000; the large ones are the
point, since a selector that finds congestion has nothing to find on a sparse
instance and every ordering rule is untested when no bucket ever holds three
agents.
"""
from __future__ import annotations

import ast
import inspect
import itertools
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

from tests import _realdata as rd                             # noqa: E402

try:
    from pairdual import hotspot
    _IMPORT_ERROR = None
except Exception as exc:                                      # pragma: no cover
    hotspot = None
    _IMPORT_ERROR = f"{type(exc).__name__}: {exc}"

# k = 20 and 24 are quiet; 409 (random-32-32-20) and 1000 (warehouse) are the
# congested end of the stored campaign and are where the bucket ordering,
# the de-duplication and the n_triples cut are actually exercised.
PLANS = [("den312d", 1, 24), ("room-32-32-4", 4, 41), ("maze-32-32-2", 1, 147),
         ("random-32-32-20", 8, 409), ("warehouse-10-20-10-2-1", 1, 1000)]

# Instances for V-HS-5.  The first three are the cheapest in the stored campaign
# and have one to four F edges, so they form no triangle at all -- they are kept
# because "no triangle exists" is a case the selector must handle.  The next two
# are the ones that make the EXACT comparison possible: their pair sets (69 and
# 197 edges) are large enough to contain 16 and 69 triangles yet small enough
# that the method definition's 600-heaviest-edge cap cannot bind, so `triangle_triples` has
# exactly one right answer and it is compared element for element.  The last is
# the congested k = 409 instance, over the cap, where only the invariants hold.
F_INSTANCES = [("maze-32-32-2", 1, 13), ("room-32-32-4", 4, 14),
               ("random-32-32-20", 2, 16),
               ("maze-32-32-2", 6, 40), ("room-32-32-4", 8, 102),
               ("random-32-32-20", 8, 409)]


def _require():
    assert hotspot is not None, (
        f"pairdual/hotspot.py must exist and import cleanly; got {_IMPORT_ERROR}")


# --------------------------------------------------------------------------
# the independent transcription of the method definition and 2.2

def o_plan_arrivals(paths, goals):
    """Section 3's T_i, written from the method definition.

        T_i = 1 + max{t : paths[i][t] != goals[i]}, and 0 when the agent never
        leaves its goal.

    Raises ValueError if the path does not end at the goal, as the method definition says.
    """
    out = []
    for i, p in enumerate(paths):
        if p[-1] != goals[i]:
            raise ValueError(f"agent {i}: path ends at {p[-1]}, goal is {goals[i]}")
        moved = [t for t, v in enumerate(p) if v != goals[i]]
        out.append(1 + max(moved) if moved else 0)
    return out


def o_hotspot_triples(paths, goals, d, n_triples=200, tau=8, min_delay=1,
                      per_bucket=1):
    """Steps 1 to 7 of the method definition, transcribed independently.

    Every ordering is written out explicitly and no set or dict is iterated for
    its order, so this function's answer is a function of its arguments alone.
    """
    T = o_plan_arrivals(paths, goals)
    k = len(paths)
    w = [T[i] - d[i] for i in range(k)]
    if any(x < 0 for x in w):
        raise ValueError("an agent arrives before its own shortest path allows")
    busy = [i for i in range(k) if w[i] >= min_delay]
    if len(busy) < 3:
        return []

    buckets = {}
    for i in busy:
        for t in range(0, T[i] + 1):
            buckets.setdefault((paths[i][t], t // tau), set()).add(i)
    keyed = [(key, sorted(ags)) for key, ags in buckets.items() if len(ags) >= 3]
    keyed.sort(key=lambda kv: (-len(kv[1]), -sum(w[i] for i in kv[1]), kv[0]))

    out, seen = [], set()
    for key, ags in keyed:
        order = sorted(ags, key=lambda i: (-w[i], i))
        for combo in itertools.islice(itertools.combinations(order, 3), per_bucket):
            trip = tuple(sorted(combo))
            if trip in seen:
                continue
            seen.add(trip)
            out.append(trip)
    return out[:n_triples]


def o_triangle_triples(edges, n_triples=200, cap=600):
    """The method definition, transcribed independently.

    Only meaningful as an exact oracle when the cap cannot bind, i.e. when
    len(F) <= cap; the caller checks that before comparing element for element.
    """
    es = {}
    for w, i, j in edges:
        w, i, j = int(w), int(i), int(j)
        if w <= 0:
            continue
        a, b = (i, j) if i < j else (j, i)
        es[(a, b)] = max(es.get((a, b), 0), w)
    kept = sorted(es.items(), key=lambda kv: (-kv[1], kv[0]))[:cap]
    weight = dict(kept)
    adj = {}
    for (a, b) in weight:
        adj.setdefault(a, set()).add(b)
        adj.setdefault(b, set()).add(a)
    found = []
    for a in sorted(adj):
        for b in sorted(x for x in adj[a] if x > a):
            for c in sorted(x for x in adj[a] & adj[b] if x > b):
                found.append((weight[(a, b)] + weight[(a, c)] + weight[(b, c)],
                              (a, b, c)))
    found.sort(key=lambda r: (-r[0], r[1]))
    return [t for _s, t in found[:n_triples]]


# --------------------------------------------------------------------------

def _plan_inputs(map_name, scen, k):
    got = rd.padded_plan(map_name, scen, k)
    if got is None:
        return None
    paths, goals, soc, dist = got
    return paths, goals, [int(v) for v in dist.d], soc


# V-HS-1

def v_plan_arrivals(jobs=None):
    _require()
    if not (rd.have_data() and rd.have_plans()):
        return {"skipped": "data/plans or data/maps_raw is absent"}
    jobs = jobs if jobs is not None else PLANS
    rows, mismatched, soc_mismatched = [], [], []
    for map_name, scen, k in jobs:
        got = _plan_inputs(map_name, scen, k)
        if got is None:
            continue
        paths, goals, d, soc = got
        want = o_plan_arrivals(paths, goals)
        have = list(hotspot.plan_arrivals(paths, goals))
        if have != want:
            bad = [(i, have[i], want[i]) for i in range(len(want))
                   if have[i] != want[i]][:5]
            mismatched.append({"map": map_name, "k": k, "first_diffs": bad})
        # LaCAM3 wrote the sum of arrival times into the file itself.
        if soc is not None and sum(have) != soc:
            soc_mismatched.append({"map": map_name, "k": k,
                                   "sum_plan_arrivals": sum(have), "soc_header": soc})
        rows.append({"map": map_name, "scen": scen, "k": k, "soc": soc,
                     "sum_T": sum(have), "max_T": max(have),
                     "horizon": len(paths[0]) - 1,
                     "n_at_goal_throughout": sum(1 for t in have if t == 0)})

    # the ValueError of the method definition
    raised = None
    map_name, scen, k = jobs[0]
    got = _plan_inputs(map_name, scen, k)
    if got is not None:
        paths, goals, _d, _soc = got
        broken = list(goals)
        broken[0] = next(v for v in range(10 ** 6) if v != goals[0])
        try:
            hotspot.plan_arrivals(paths, broken)
            raised = "nothing"
        except ValueError:
            raised = "ValueError"
        except Exception as exc:
            raised = f"{type(exc).__name__}"
    return {"rows": rows, "mismatched": mismatched,
            "soc_mismatched": soc_mismatched, "raised": raised}


# V-HS-2

_CHILD = r"""
import os, sys
sys.path.insert(0, %r)
from tests import _realdata as rd
from pairdual import hotspot
paths, goals, soc, dist = rd.padded_plan(%r, %d, %d)
d = [int(v) for v in dist.d]
a = hotspot.hotspot_triples(paths, goals, d, n_triples=%d)
edges, _res = rd.pair_edges(%r, %d, %d)
b = hotspot.triangle_triples([(int(w), int(i), int(j)) for w, i, j in edges],
                             n_triples=%d)
print(repr([tuple(t) for t in a]))
print(repr([tuple(t) for t in b]))
"""


def v_determinism(map_name="random-32-32-20", scen=8, k=409, n=60,
                  seeds=("0", "1", "12345")):
    """The same list in this process, and in fresh ones with the hash seed varied.

    A selector that iterated a set of agents would produce a different order in
    a process started with a different PYTHONHASHSEED, and the campaign would
    then be irreproducible in a way no single-process test can see.
    """
    _require()
    if not (rd.have_data() and rd.have_plans()):
        return {"skipped": "data/plans or data/maps_raw is absent"}
    got = _plan_inputs(map_name, scen, k)
    if got is None:
        return {"skipped": f"no stored plan for {map_name} scen{scen} k{k}"}
    paths, goals, d, _soc = got
    edges, _res = rd.pair_edges(map_name, scen, k)
    edges = [(int(w), int(i), int(j)) for w, i, j in edges]

    here_h = [tuple(t) for t in hotspot.hotspot_triples(paths, goals, d, n_triples=n)]
    here_t = [tuple(t) for t in hotspot.triangle_triples(edges, n_triples=n)]
    repeats = 0
    for _ in range(3):
        if [tuple(t) for t in hotspot.hotspot_triples(paths, goals, d, n_triples=n)] \
                != here_h:
            repeats += 1
        if [tuple(t) for t in hotspot.triangle_triples(edges, n_triples=n)] != here_t:
            repeats += 1

    code = _CHILD % (ROOT, map_name, scen, k, n, map_name, scen, k, n)
    fresh = []
    for seed in seeds:
        env = dict(os.environ)
        env["PYTHONHASHSEED"] = seed
        proc = subprocess.run([sys.executable, "-c", code], capture_output=True,
                              text=True, cwd=ROOT, env=env, timeout=1800)
        if proc.returncode != 0:
            fresh.append({"seed": seed, "error": (proc.stderr or "")[-500:]})
            continue
        lines = proc.stdout.strip().splitlines()
        fresh.append({"seed": seed,
                      "hotspot": ast.literal_eval(lines[-2]),
                      "triangle": ast.literal_eval(lines[-1])})
    return {"in_process_differences": repeats, "here_hotspot": here_h,
            "here_triangle": here_t, "fresh": fresh,
            "n_hotspot": len(here_h), "n_triangle": len(here_t)}


# V-HS-3 and V-HS-4

def v_hotspot(jobs=None, settings=((200, 8, 1, 1), (50, 4, 2, 2), (30, 16, 3, 1))):
    _require()
    if not (rd.have_data() and rd.have_plans()):
        return {"skipped": "data/plans or data/maps_raw is absent"}
    jobs = jobs if jobs is not None else PLANS
    rows, shape, mismatch = [], [], []
    for map_name, scen, k in jobs:
        got = _plan_inputs(map_name, scen, k)
        if got is None:
            continue
        paths, goals, d, _soc = got
        T = o_plan_arrivals(paths, goals)
        w = [T[i] - d[i] for i in range(k)]
        for n_triples, tau, min_delay, per_bucket in settings:
            have = [tuple(t) for t in hotspot.hotspot_triples(
                paths, goals, d, n_triples=n_triples, tau=tau,
                min_delay=min_delay, per_bucket=per_bucket)]
            want = o_hotspot_triples(paths, goals, d, n_triples=n_triples,
                                     tau=tau, min_delay=min_delay,
                                     per_bucket=per_bucket)
            tag = {"map": map_name, "k": k, "n_triples": n_triples, "tau": tau,
                   "min_delay": min_delay, "per_bucket": per_bucket}
            if have != want:
                mismatch.append({**tag, "n_have": len(have), "n_want": len(want),
                                 "first_have": have[:3], "first_want": want[:3]})
            for t in have:
                if len(t) != 3 or len(set(t)) != 3:
                    shape.append({**tag, "why": f"not three distinct agents: {t}"})
                if list(t) != sorted(t):
                    shape.append({**tag, "why": f"not a sorted tuple: {t}"})
                if any(not (0 <= a < k) for a in t):
                    shape.append({**tag, "why": f"agent out of range: {t}"})
                for a in t:
                    if w[a] < min_delay:
                        shape.append({**tag, "why": f"agent {a} has w={w[a]} "
                                                    f"< min_delay={min_delay}"})
            if len(have) > n_triples:
                shape.append({**tag, "why": f"returned {len(have)} > n_triples"})
            if len(set(have)) != len(have):
                shape.append({**tag, "why": "duplicate triples"})
            rows.append({**tag, "n": len(have), "n_busy": sum(1 for x in w
                                                             if x >= min_delay)})

    # the method definition: fewer than three busy agents -> []
    empty_cases = []
    for map_name, scen, k in jobs[:1]:
        got = _plan_inputs(map_name, scen, k)
        if got is None:
            continue
        paths, goals, d, _soc = got
        huge = 10 ** 9
        empty_cases.append(("min_delay=1e9",
                            list(hotspot.hotspot_triples(paths, goals, d,
                                                         min_delay=huge))))
        empty_cases.append(("k=2", list(hotspot.hotspot_triples(
            paths[:2], goals[:2], d[:2]))))
        empty_cases.append(("k=0", list(hotspot.hotspot_triples([], [], []))))
    return {"rows": rows, "shape": shape, "mismatch": mismatch,
            "empty_cases": empty_cases}


def v_negative_w():
    """The method definition: a w_i below zero is a ValueError, not a silent drop."""
    _require()
    if not (rd.have_data() and rd.have_plans()):
        return {"skipped": "data/plans or data/maps_raw is absent"}
    got = _plan_inputs(*PLANS[0])
    if got is None:
        return {"skipped": "no stored plan"}
    paths, goals, d, _soc = got
    inflated = list(d)
    inflated[0] = max(d) + 10 ** 6
    try:
        hotspot.hotspot_triples(paths, goals, inflated)
        return {"raised": "nothing"}
    except ValueError:
        return {"raised": "ValueError"}
    except Exception as exc:
        return {"raised": type(exc).__name__}


# V-HS-5

def v_triangle(jobs=None, n_triples=200):
    _require()
    if not rd.have_data():
        return {"skipped": "data/maps_raw is absent"}
    jobs = jobs if jobs is not None else F_INSTANCES
    rows, bad, mismatch = [], [], []
    for map_name, scen, k in jobs:
        edges, _res = rd.pair_edges(map_name, scen, k)
        edges = [(int(w), int(i), int(j)) for w, i, j in edges]
        have = [tuple(t) for t in hotspot.triangle_triples(edges, n_triples=n_triples)]
        present = {}
        for w, i, j in edges:
            a, b = (i, j) if i < j else (j, i)
            present[(a, b)] = max(present.get((a, b), 0), w)
        scores = []
        for t in have:
            if len(t) != 3 or len(set(t)) != 3 or list(t) != sorted(t):
                bad.append({"map": map_name, "k": k,
                            "why": f"not a sorted triple of distinct agents: {t}"})
                continue
            a, b, c = t
            missing = [e for e in ((a, b), (a, c), (b, c)) if e not in present]
            if missing:
                bad.append({"map": map_name, "k": k,
                            "why": f"triple {t} is not a triangle of F; "
                                   f"missing {missing}"})
                continue
            scores.append(present[(a, b)] + present[(a, c)] + present[(b, c)])
        if scores != sorted(scores, reverse=True):
            drops = [(x, have[x]) for x in range(1, len(scores))
                     if scores[x] > scores[x - 1]][:3]
            bad.append({"map": map_name, "k": k,
                        "why": f"not ordered by -score; rises at {drops}"})
        if len(have) > n_triples:
            bad.append({"map": map_name, "k": k, "why": f"{len(have)} > n_triples"})
        if len(set(have)) != len(have):
            bad.append({"map": map_name, "k": k, "why": "duplicate triples"})
        # exact comparison where the method definition's 600-edge cap cannot bind
        exact = len(present) <= 600
        if exact:
            want = o_triangle_triples(edges, n_triples=n_triples)
            if have != want:
                mismatch.append({"map": map_name, "k": k, "n_have": len(have),
                                 "n_want": len(want), "first_have": have[:3],
                                 "first_want": want[:3]})
        rows.append({"map": map_name, "scen": scen, "k": k, "n_edges": len(present),
                     "n": len(have), "exact_comparison": exact})
    return {"rows": rows, "bad": bad, "mismatch": mismatch}


# V-HS-6

def v_no_F_condition(map_name="random-32-32-20", scen=8, k=409, n=200):
    """The beta_3 seed rule must not be back, in any form.

    Two independent ways of establishing it:

      structural  `hotspot_triples` is not given F.  Its parameters are the plan,
                  the goals, the distances and four scalars, so it cannot apply a
                  condition about F even in principle.  Checked on the signature.
      measured    the agents it does propose are counted for incidence in F.
                  A seed rule that required a seed to have NO incident edge in F
                  would fire only on truncated pairs and would score zero here.
    """
    _require()
    sig = inspect.signature(hotspot.hotspot_triples)
    params = list(sig.parameters)
    looks_like_F = [p for p in params
                    if p.lower() in ("edges", "f", "f_edges", "pairs", "weighted_pairs",
                                     "f_cg", "card", "cardinal")]
    out = {"params": params, "looks_like_F": looks_like_F}
    if not (rd.have_data() and rd.have_plans()):
        out["skipped"] = "data/plans or data/maps_raw is absent"
        return out
    got = _plan_inputs(map_name, scen, k)
    if got is None:
        out["skipped"] = f"no stored plan for {map_name} scen{scen} k{k}"
        return out
    paths, goals, d, _soc = got
    edges, _res = rd.pair_edges(map_name, scen, k)
    incident = set()
    fpair = set()
    for w, i, j in edges:
        incident.add(int(i))
        incident.add(int(j))
        fpair.add((min(int(i), int(j)), max(int(i), int(j))))
    trips = [tuple(t) for t in hotspot.hotspot_triples(paths, goals, d, n_triples=n)]
    out.update({
        "n_triples": len(trips),
        "n_agents_in_F": len(incident),
        "triples_with_an_F_agent": sum(1 for t in trips
                                       if any(a in incident for a in t)),
        "triples_all_in_F": sum(1 for t in trips
                                if all(a in incident for a in t)),
        "triples_containing_an_F_edge": sum(
            1 for t in trips
            if any((min(a, b), max(a, b)) in fpair
                   for a, b in itertools.combinations(t, 2))),
    })
    return out


# --------------------------------------------------------------------------

def test_v_hs_1_plan_arrivals():
    r = v_plan_arrivals()
    if "skipped" in r:
        print(f"   V-HS-1 skipped: {r['skipped']}")
        return
    for o in r["rows"]:
        print(f"   V-HS-1 {o['map']} scen={o['scen']} k={o['k']}: sum T={o['sum_T']} "
              f"(LaCAM3 header soc={o['soc']}) max T={o['max_T']} "
              f"horizon={o['horizon']} at-goal-throughout={o['n_at_goal_throughout']}")
    print(f"   V-HS-1: {len(r['rows'])} plans; {len(r['mismatched'])} disagree with "
          f"Section 3's definition, {len(r['soc_mismatched'])} disagree with the "
          f"stored soc; wrong-goal case raised {r['raised']}")
    if len(r["rows"]) < 3:
        import pytest
        pytest.skip("needs the stored LaCAM3 plans of the congested instances in data/plans, "
                    "which only the full campaign writes (found %d of %d)"
                    % (len(r["rows"]), len(PLANS)))
    assert max(o["k"] for o in r["rows"]) >= 400, "only small plans were read"
    assert not r["mismatched"], r["mismatched"][:3]
    assert not r["soc_mismatched"], r["soc_mismatched"][:3]
    assert r["raised"] == "ValueError", (
        f"a path not ending at its goal must raise ValueError; got {r['raised']}")


def test_v_hs_2_determinism():
    r = v_determinism()
    if "skipped" in r:
        print(f"   V-HS-2 skipped: {r['skipped']}")
        return
    print(f"   V-HS-2: {r['n_hotspot']} hotspot triples, {r['n_triangle']} triangle "
          f"triples; {r['in_process_differences']} in-process differences over "
          f"6 repeats; {len(r['fresh'])} fresh processes")
    assert r["in_process_differences"] == 0
    assert r["n_hotspot"] > 0, "the selector returned nothing; determinism is vacuous"
    for f in r["fresh"]:
        assert "error" not in f, f
        print(f"   V-HS-2 PYTHONHASHSEED={f['seed']}: hotspot matches="
              f"{f['hotspot'] == r['here_hotspot']} triangle matches="
              f"{f['triangle'] == r['here_triangle']}")
        assert f["hotspot"] == r["here_hotspot"], (
            f"hotspot_triples changed under PYTHONHASHSEED={f['seed']}")
        assert f["triangle"] == r["here_triangle"], (
            f"triangle_triples changed under PYTHONHASHSEED={f['seed']}")


def test_v_hs_3_4_hotspot():
    r = v_hotspot()
    if "skipped" in r:
        print(f"   V-HS-3/4 skipped: {r['skipped']}")
        return
    for o in r["rows"]:
        print(f"   V-HS-3/4 {o['map']} k={o['k']} tau={o['tau']} "
              f"min_delay={o['min_delay']} per_bucket={o['per_bucket']}: "
              f"{o['n']} triples of {o['n_triples']} asked, {o['n_busy']} busy agents")
    for name, got in r["empty_cases"]:
        print(f"   V-HS-3 {name}: {got}")
    print(f"   V-HS-3: {len(r['shape'])} shape violations; "
          f"V-HS-4: {len(r['mismatch'])} disagreements with the transcription")
    if not r["rows"]:
        import pytest
        pytest.skip("needs the stored LaCAM3 plans of the congested instances in data/plans, "
                    "which only the full campaign writes")
    assert any(o["n"] > 0 for o in r["rows"]), \
        "no setting produced a triple; the selector was never exercised"
    assert max(o["n"] for o in r["rows"]) >= 10, \
        "the largest result was under ten triples; the ordering rules are untested"
    assert not r["shape"], r["shape"][:3]
    assert not r["mismatch"], r["mismatch"][:3]
    for name, got in r["empty_cases"]:
        assert got == [], f"{name} must give [] (the method definition), got {got[:3]}"
    q = v_negative_w()
    print(f"   V-HS-3 negative w_i raised {q.get('raised')}")
    if "skipped" not in q:
        assert q["raised"] == "ValueError", q


def test_v_hs_5_triangle():
    r = v_triangle()
    if "skipped" in r:
        print(f"   V-HS-5 skipped: {r['skipped']}")
        return
    for o in r["rows"]:
        print(f"   V-HS-5 {o['map']} scen={o['scen']} k={o['k']}: {o['n_edges']} "
              f"F edges -> {o['n']} triangles; exact comparison="
              f"{o['exact_comparison']}")
    print(f"   V-HS-5: {len(r['bad'])} invariant violations, "
          f"{len(r['mismatch'])} disagreements with the transcription")
    assert any(o["n"] > 0 for o in r["rows"]), \
        "no instance produced a triangle; the selector was never exercised"
    assert any(o["exact_comparison"] and o["n"] > 0 for o in r["rows"]), \
        "the exact comparison never ran"
    assert not r["bad"], r["bad"][:3]
    assert not r["mismatch"], r["mismatch"][:3]


def test_v_hs_6_no_F_condition():
    r = v_no_F_condition()
    print(f"   V-HS-6 hotspot_triples parameters: {r['params']}")
    assert not r["looks_like_F"], (
        f"hotspot_triples takes {r['looks_like_F']}; the method definition says the selector is "
        f"given only the plan, the distances and its scalars, so that the beta_3 "
        f"seed rule's F-condition cannot be applied")
    if "skipped" in r:
        print(f"   V-HS-6 measurement skipped: {r['skipped']}")
        return
    print(f"   V-HS-6: of {r['n_triples']} proposed triples, "
          f"{r['triples_with_an_F_agent']} contain an agent incident to F, "
          f"{r['triples_all_in_F']} have all three incident, and "
          f"{r['triples_containing_an_F_edge']} contain an actual F edge "
          f"({r['n_agents_in_F']} agents are incident to F)")
    assert r["n_triples"] > 0
    assert r["triples_with_an_F_agent"] > 0, (
        "not one proposed triple touches F: this is the signature of the beta_3 "
        "seed rule, which required a seed to have no incident edge in F and which "
        "the method definition forbids reappearing in any form")


if __name__ == "__main__":
    for fn in (test_v_hs_6_no_F_condition, test_v_hs_1_plan_arrivals,
               test_v_hs_5_triangle, test_v_hs_3_4_hotspot,
               test_v_hs_2_determinism):
        fn()
    print("[V-HS] hotspot selectors: all checks pass")
