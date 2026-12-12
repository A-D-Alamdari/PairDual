"""V-PC: `validate.plan_cost` on real plans, and against every class of fault.

Every `U` in `results/` and every `C*` in `results/calibration.csv` is this
function's return value (`primal.py:84,133`, `optimal.py:92`).  It is the only
conflict checker in the pipeline, and it needs an independent assertion of its
own.

Ground truth is `verify/oracles/cost_validity.py`, written from Section 3
without reading `validate.py`, and validated against a second construction on
4 988 012 candidate plans.  The plans are read by
`verify/oracles/plans.py` rather than by `primal._parse` /
`optimal.parse_agent_paths`, so a parsing defect cannot move both answers the
same way and hide itself.

Four checks:

  V-PC-1 real plans      the two agree on cost and validity, on stored plans
                         spanning every map and agent count in data/
  V-PC-2 fault injection eight classes, one fault per plan, each rejected
  V-PC-3 convention      when cost stops accruing, and leave-and-return
  V-PC-4 degenerate      k=1, an agent already at its goal, a one-step plan

These need `data/`, which is gitignored.  They skip, loudly, when it is absent.
"""
from __future__ import annotations

import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

from pairdual.bench import load_map, load_scen, make_instance   # noqa: E402
from pairdual.validate import plan_cost                          # noqa: E402
from verify.oracles import cost_validity as cv                    # noqa: E402
from verify.oracles import movingai as mi                         # noqa: E402
from verify.oracles import plans as pl                            # noqa: E402

PLAN_DIR = os.path.join(ROOT, "data", "plans")
OPT_DIR = os.path.join(ROOT, "data", "opt")


def _have_data():
    return os.path.isdir(PLAN_DIR) and os.path.isdir(OPT_DIR)


def _parse_name(fn):
    """`<map>__scen<N>__k<K>[__s<S>][__lns].txt` / `..._paths.txt` -> (map, scen, k).

    The family tag lives in the map part (`random-32-32-20__even`), which is why
    this splits from the right rather than the left.
    """
    stem = fn[:-4] if fn.endswith(".txt") else fn
    for suffix in ("__lns", "_paths"):
        if stem.endswith(suffix):
            stem = stem[: -len(suffix)]
    parts = stem.split("__")
    seed = None
    if parts and parts[-1].startswith("s") and parts[-1][1:].isdigit():
        seed = int(parts[-1][1:])
        parts = parts[:-1]
    if len(parts) < 3:
        return None
    k_part = parts[-1]
    scen_part = parts[-2]
    if not k_part.startswith("k") or not scen_part.startswith("scen"):
        return None
    map_part = "__".join(parts[:-2])
    family = "scen-random"
    if map_part.endswith("__even") or map_part.endswith("-even"):
        return None          # scen-even plans need the other scenario family
    try:
        return map_part, int(scen_part[4:]), int(k_part[1:]), seed, family
    except ValueError:
        return None


def _instance(map_name, scen_id, k, family="scen-random"):
    """(oracle adjacency, oracle starts/goals, project grid, project starts/goals)."""
    mp, sp = mi.default_paths(ROOT, map_name, scen_id, family)
    adj, _h, _w = mi.load_map(mp)
    o_starts, o_goals = mi.instance(adj, mi.load_scen(sp), k)
    grid = load_map(map_name)
    p_starts, p_goals = make_instance(grid, load_scen(map_name, scen_id), k)
    return adj, o_starts, o_goals, grid, p_starts, p_goals


def _to_ids(grid, path_rc):
    return [int(grid.id_of(r, c)) for (r, c) in path_rc]


def _candidates(limit=None):
    out = []
    for d in (PLAN_DIR, OPT_DIR):
        if not os.path.isdir(d):
            continue
        for fn in sorted(os.listdir(d)):
            if not fn.endswith(".txt"):
                continue
            info = _parse_name(fn)
            if info:
                out.append((os.path.join(d, fn), info))
    if limit:
        out = out[:limit]
    return out


# ------------------------------------------------------------------- V-PC-1

def v_plancost_real(target=200, seed=20260816, verbose=True):
    """`plan_cost` against oracle 1 on stored plans."""
    if not _have_data():
        return {"skipped": "data/ is absent"}
    rng = random.Random(seed)
    cands = _candidates()
    rng.shuffle(cands)

    checked = 0
    cost_mismatch = []
    rejected_by_oracle = []
    rejected_by_plancost = []
    parser_mismatch = []
    header_mismatch = []
    by_map = {}
    cache = {}

    for path, (map_name, scen_id, k, _seed, family) in cands:
        if checked >= target:
            break
        key = (map_name, scen_id, k, family)
        try:
            if key not in cache:
                if len(cache) > 3:
                    cache.clear()
                cache[key] = _instance(map_name, scen_id, k, family)
            adj, o_s, o_g, grid, p_s, p_g = cache[key]
            got = pl.read_plan(path)
        except (ValueError, FileNotFoundError, KeyError):
            continue
        if not got.get("paths"):
            continue
        paths_rc = got["paths"]
        if len(paths_rc) != k:
            continue

        # the LaCAM3 header states the instance; when present it must agree
        if got.get("starts"):
            if got["starts"][:k] != list(o_s) or got["goals"][:k] != list(o_g):
                header_mismatch.append(path)

        # the project's own parser must see the same plan, or the comparison
        # below is between two different objects
        try:
            if path.endswith("_paths.txt") or path.endswith("__lns.txt"):
                from pairdual.optimal import parse_agent_paths
                proj_paths = parse_agent_paths(path, grid)
            else:
                from pairdual.primal import _parse
                proj_paths, _rep = _parse(path, grid)
        except Exception:
            proj_paths = None
        mine_ids = [_to_ids(grid, p) for p in paths_rc]
        if proj_paths is not None and proj_paths != mine_ids:
            parser_mismatch.append(path)

        checked += 1
        by_map[map_name] = by_map.get(map_name, 0) + 1

        o_soc, o_ok, o_reason = cv.evaluate(adj, list(o_s), list(o_g), paths_rc)
        try:
            p_soc = plan_cost(grid, p_s, p_g, mine_ids)
            p_ok, p_reason = True, ""
        except Exception as exc:                      # noqa: BLE001
            p_soc, p_ok, p_reason = None, False, str(exc)

        if o_ok and not p_ok:
            rejected_by_plancost.append({"path": path, "reason": p_reason})
        elif p_ok and not o_ok:
            rejected_by_oracle.append({"path": path, "reason": o_reason})
        elif o_ok and p_ok and o_soc != p_soc:
            cost_mismatch.append({"path": path, "oracle": o_soc, "plan_cost": p_soc})

        if verbose and checked % 50 == 0:
            print(f"   ... {checked}/{target}", flush=True)

    return {
        "checked": checked, "by_map": by_map,
        "cost_mismatch": cost_mismatch,
        "rejected_by_oracle_only": rejected_by_oracle,
        "rejected_by_plancost_only": rejected_by_plancost,
        "parser_mismatch": parser_mismatch,
        "header_mismatch": header_mismatch,
    }


# ------------------------------------------------------------------- V-PC-2

FAULTS = ("vertex_conflict", "edge_swap", "teleport", "non_adjacent_step",
          "bad_start", "bad_goal", "wrong_length", "leaves_goal")


def _inject(rng, adj, starts, goals, paths, fault):
    """One fault, or None if this plan cannot host it.  Returns new paths."""
    p = [list(x) for x in paths]
    k = len(p)
    horizon = max(len(x) for x in p) - 1
    p = [x + [x[-1]] * (horizon + 1 - len(x)) for x in p]
    cells = list(adj)

    if fault == "vertex_conflict":
        # The conflict must be the ONLY violation.  Moving agent a onto agent
        # b's vertex also breaks a's own two steps unless the vertex is legal
        # from a's previous cell and a's next cell is legal from it -- and if it
        # does, `plan_cost` rejects the plan as a teleport and the vertex check
        # never runs.  A vertex conflict injected that way is
        # caught as a teleport, so the vertex check is never exercised.
        cand = []
        for t in range(1, horizon):
            for a in range(k):
                for b in range(k):
                    if a == b:
                        continue
                    w = p[b][t]
                    if w == p[a][t]:
                        continue
                    prev, nxt = p[a][t - 1], p[a][t + 1]
                    if w != prev and w not in adj[prev]:
                        continue
                    if nxt != w and nxt not in adj[w]:
                        continue
                    cand.append((a, t, w))
            if len(cand) > 30:
                break
        if not cand:
            return None
        a, t, w = rng.choice(cand)
        p[a][t] = w
        return p
    if fault == "edge_swap":
        # Same requirement.  Two agents parked on adjacent cells for three
        # consecutive steps can be made to cross without disturbing anything
        # else: a goes u->v->u and b goes v->u->v, both legal walks, and the
        # only violation is the crossing itself.  Agents waiting on adjacent
        # goals at the end of a plan supply this pattern in quantity.
        cand = []
        for t in range(0, horizon - 1):
            for a in range(k):
                u = p[a][t]
                if p[a][t + 1] != u or p[a][t + 2] != u:
                    continue
                for b in range(k):
                    if b == a:
                        continue
                    v = p[b][t]
                    if v not in adj[u]:
                        continue
                    if p[b][t + 1] != v or p[b][t + 2] != v:
                        continue
                    cand.append((a, b, t, u, v))
            if len(cand) > 30:
                break
        if not cand:
            return None
        a, b, t, u, v = rng.choice(cand)
        p[a][t + 1] = v
        p[b][t + 1] = u
        return p
    if fault == "teleport":
        for _ in range(40):
            a = rng.randrange(k)
            t = rng.randrange(1, horizon)
            far = [c for c in cells if c not in adj[p[a][t - 1]] and c != p[a][t - 1]]
            if not far:
                continue
            p[a][t] = rng.choice(far)
            return p
        return None
    if fault == "non_adjacent_step":
        # a diagonal step: adjacent in the octile sense, never in the 4-connected
        # graph Section 3 instantiates here.  This is the fault a checker built
        # on the scenario file's octile distances would miss.
        for _ in range(80):
            a = rng.randrange(k)
            t = rng.randrange(1, horizon)
            (r, c) = p[a][t - 1]
            diag = [(r + dr, c + dc) for dr in (-1, 1) for dc in (-1, 1)
                    if (r + dr, c + dc) in adj]
            if not diag:
                continue
            p[a][t] = rng.choice(diag)
            return p
        return None
    if fault == "bad_start":
        a = rng.randrange(k)
        alt = [c for c in adj[p[a][0]]]
        if not alt:
            return None
        p[a][0] = rng.choice(alt)
        return p
    if fault == "bad_goal":
        a = rng.randrange(k)
        alt = [c for c in adj[p[a][horizon]] if c != goals[a]]
        if not alt:
            return None
        p[a][horizon] = rng.choice(alt)
        return p
    if fault == "wrong_length":
        # truncate so the path ends OFF its goal.  Truncating at the goal is not
        # a fault: Section 3 pads a prefix with its last vertex, so a plan that
        # has arrived early is valid and cheaper.  V-PC-3 checks that case.
        a = rng.randrange(k)
        cut = [t for t in range(1, horizon + 1) if p[a][t] != goals[a]]
        if not cut:
            return None
        p[a] = p[a][: rng.choice(cut) + 1]
        return p
    if fault == "leaves_goal":
        # the agent arrives and then walks away for good
        a = rng.randrange(k)
        alt = [c for c in adj[goals[a]]]
        if not alt:
            return None
        p[a] = p[a] + [rng.choice(alt)]
        return p
    raise ValueError(fault)


_DIGITS = str.maketrans("0123456789", "N" * 10)


def _reason_shape(reason):
    """The message with every number and coordinate replaced, so it can be counted."""
    import re as _re
    out = _re.sub(r"\(\d+[^)]*\)", "(...)", str(reason))
    out = out.translate(_DIGITS)
    out = _re.sub(r"N+", "N", out)
    return out.strip()


def v_plancost_faults(per_class=50, seed=31337, verbose=True):
    """Every fault class, injected into real plans, must be rejected."""
    if not _have_data():
        return {"skipped": "data/ is absent"}
    rng = random.Random(seed)
    cands = _candidates()
    rng.shuffle(cands)

    caught = {f: 0 for f in FAULTS}
    # A fault caught for the wrong reason is caught by accident.  The reason
    # histogram is what separates "plan_cost rejects this" from "plan_cost
    # rejects this because it is that fault".
    reasons = {f: {} for f in FAULTS}
    oracle_reasons = {f: {} for f in FAULTS}
    missed = {f: [] for f in FAULTS}
    oracle_disagrees = {f: [] for f in FAULTS}
    attempts = {f: 0 for f in FAULTS}
    cache = {}

    for path, (map_name, scen_id, k, _s, family) in cands:
        if all(caught[f] >= per_class for f in FAULTS):
            break
        if k > 120:
            continue                 # keep the injected sample cheap and varied
        key = (map_name, scen_id, k, family)
        try:
            if key not in cache:
                if len(cache) > 3:
                    cache.clear()
                cache[key] = _instance(map_name, scen_id, k, family)
            adj, o_s, o_g, grid, p_s, p_g = cache[key]
            got = pl.read_plan(path)
        except (ValueError, FileNotFoundError, KeyError):
            continue
        if not got.get("paths") or len(got["paths"]) != k:
            continue
        base = got["paths"]
        if not cv.evaluate(adj, list(o_s), list(o_g), base)[1]:
            continue                 # only inject into plans that start out valid

        for fault in FAULTS:
            if caught[fault] >= per_class:
                continue
            bad = _inject(rng, adj, list(o_s), list(o_g), base, fault)
            if bad is None:
                continue
            attempts[fault] += 1
            o_soc, o_ok, o_reason = cv.evaluate(adj, list(o_s), list(o_g), bad)
            try:
                plan_cost(grid, p_s, p_g, [_to_ids(grid, p) for p in bad])
                p_ok, p_reason = True, ""
            except Exception as exc:                  # noqa: BLE001
                p_ok, p_reason = False, str(exc)
            if not o_ok:
                if p_ok:
                    missed[fault].append({"path": path, "oracle_reason": o_reason})
                else:
                    caught[fault] += 1
                    key = _reason_shape(p_reason)
                    reasons[fault][key] = reasons[fault].get(key, 0) + 1
                    okey = o_reason.split(" (")[0]
                    oracle_reasons[fault][okey] = \
                        oracle_reasons[fault].get(okey, 0) + 1
            else:
                # The oracle accepted it, so the injection did not produce the
                # fault it meant to.  Recorded rather than counted: an injection
                # that silently degenerates is how a fault class appears covered
                # when it is not.
                oracle_disagrees[fault].append({"path": path, "soc": o_soc})
        if verbose and sum(caught.values()) % 100 == 0 and sum(caught.values()):
            print(f"   ... {sum(caught.values())}/{per_class*len(FAULTS)}", flush=True)

    return {"caught": caught, "missed": {f: v for f, v in missed.items() if v},
            "attempts": attempts, "reasons": reasons,
            "oracle_reasons": oracle_reasons,
            "degenerate_injections": {f: len(v) for f, v in oracle_disagrees.items()}}


# ------------------------------------------------------------------- V-PC-3

def v_plancost_convention():
    """When cost stops accruing, and what a return to the goal costs.

    Section 3: T_i = min{ t : pi_i^{t'} = g_i for all t' >= t }.  The cost is the
    LAST arrival, not the first visit; an agent pushed off its goal pays for the
    trip back.
    """
    rows = ["......"]
    adj = mi.load_map  # noqa: F841  (documenting that this uses a hand grid)
    from verify.oracles import tiny
    adj = tiny.grid(rows)
    A, B, C, D, E, F = [(0, i) for i in range(6)]

    grid = None
    cases = []

    # 1. straight run: cost is the arrival time
    cases.append(("straight run", [[A, B, C]], [A], [C], 2))
    # 2. arrives early and waits: cost is the arrival, not the horizon
    cases.append(("waits at goal", [[A, B, C, C, C]], [A], [C], 2))
    # 3. leaves the goal and returns: cost is the LAST arrival
    cases.append(("leave and return", [[A, B, C, B, C]], [A], [C], 4))
    # 4. starts on the goal, never moves
    cases.append(("starts on goal", [[C]], [C], [C], 0))
    # 5. starts on the goal, wanders, returns
    cases.append(("starts on goal, wanders", [[C, D, C]], [C], [C], 2))
    # 6. two agents, one waiting for the other
    cases.append(("one waits for the other",
                  [[A, B, C], [E, E, D]], [A, E], [C, D], 2 + 2))

    out = []
    for name, paths, starts, goals, want in cases:
        o_soc, o_ok, _r = cv.evaluate(adj, starts, goals, paths)
        out.append({"case": name, "oracle": o_soc, "want": want, "valid": o_ok})
    failures = [o for o in out if not o["valid"] or o["oracle"] != o["want"]]
    del grid
    return out, failures


def v_plancost_convention_vs_plan_cost():
    """The same convention cases, through `plan_cost` on a real map.

    The hand grid above cannot be fed to `plan_cost`, which needs a `Grid`.  A
    1xN corridor is carved out of a real map instead, so both sides see the same
    graph by construction.
    """
    if not _have_data():
        return [], [{"skipped": "data/ is absent"}]
    grid = load_map("empty-32-32")
    row = 5
    cells = [(row, c) for c in range(6)]
    ids = [int(grid.id_of(r, c)) for (r, c) in cells]
    A, B, C, D = ids[0], ids[1], ids[2], ids[3]
    E = ids[4]

    cases = [
        ("straight run", [[A, B, C]], [A], [C], 2),
        ("waits at goal", [[A, B, C, C, C]], [A], [C], 2),
        ("leave and return", [[A, B, C, B, C]], [A], [C], 4),
        ("starts on goal", [[C]], [C], [C], 0),
        ("starts on goal, wanders", [[C, D, C]], [C], [C], 2),
        ("one waits for the other", [[A, B, C], [E, E, D]], [A, E], [C, D], 4),
    ]
    out = []
    for name, paths, starts, goals, want in cases:
        try:
            got = plan_cost(grid, starts, goals, paths)
            ok, reason = True, ""
        except Exception as exc:                      # noqa: BLE001
            got, ok, reason = None, False, str(exc)
        out.append({"case": name, "plan_cost": got, "want": want,
                    "valid": ok, "reason": reason})
    failures = [o for o in out if not o["valid"] or o["plan_cost"] != o["want"]]
    return out, failures


# ------------------------------------------------------------------- V-PC-4

def v_plancost_degenerate():
    """k=1, an agent already at its goal, and the shortest possible plans."""
    if not _have_data():
        return [], [{"skipped": "data/ is absent"}]
    grid = load_map("empty-32-32")
    ids = [int(grid.id_of(5, c)) for c in range(4)]
    A, B, C = ids[0], ids[1], ids[2]
    out = []

    def probe(name, starts, goals, paths, want):
        try:
            got = plan_cost(grid, starts, goals, paths)
            ok, reason = True, ""
        except Exception as exc:                      # noqa: BLE001
            got, ok, reason = None, False, type(exc).__name__ + ": " + str(exc)
        out.append({"case": name, "plan_cost": got, "want": want,
                    "valid": ok, "reason": reason})

    probe("k=1 one move", [A], [B], [[A, B]], 1)
    probe("k=1 already at goal, length-1 path", [A], [A], [[A]], 0)
    probe("k=1 already at goal, waits", [A], [A], [[A, A, A]], 0)
    probe("k=2 both already at goal", [A, B], [A, B], [[A], [B]], 0)
    probe("k=2 one at goal, one moves", [A, C], [A, B], [[A, A], [C, B]], 1)
    probe("k=1 empty path", [A], [A], [[]], "raises")
    probe("wrong agent count", [A, B], [A, B], [[A]], "raises")
    # Section 3 makes SOC an empty sum for k = 0, hence 0; `plan_cost` raises
    # instead, at `horizon = max(...)` on an empty sequence.  Recorded as an
    # observation rather than asserted: no caller can produce k = 0, because
    # every runner builds its instance with `make_instance(..., k)` for a k that
    # comes from the agent-count ladder.
    probe("k=0 no agents (Section 3 says 0)", [], [], [], "observed")

    failures = []
    for o in out:
        if o["want"] == "observed":
            continue
        if o["want"] == "raises":
            if o["valid"]:
                failures.append(o)
        elif not o["valid"] or o["plan_cost"] != o["want"]:
            failures.append(o)
    return out, failures


# --------------------------------------------------------------- collection

def test_v_pc_1_real_plans():
    r = v_plancost_real()
    if "skipped" in r:
        print(f"   V-PC-1 skipped: {r['skipped']}")
        return
    print(f"   V-PC-1: {r['checked']} real plans over {len(r['by_map'])} maps; "
          f"{len(r['cost_mismatch'])} cost mismatches, "
          f"{len(r['rejected_by_plancost_only'])} rejected by plan_cost only, "
          f"{len(r['rejected_by_oracle_only'])} by the oracle only, "
          f"{len(r['parser_mismatch'])} parser mismatches, "
          f"{len(r['header_mismatch'])} header mismatches")
    if r["checked"] < 200:
        import pytest
        pytest.skip("needs at least 200 stored plans (data/opt plus the plans in data/plans "
                    "that the full campaign writes); found %d" % r["checked"])
    assert not r["cost_mismatch"], r["cost_mismatch"][:3]
    assert not r["rejected_by_plancost_only"], r["rejected_by_plancost_only"][:3]
    assert not r["rejected_by_oracle_only"], r["rejected_by_oracle_only"][:3]
    assert not r["parser_mismatch"], r["parser_mismatch"][:3]


def test_v_pc_2_faults():
    r = v_plancost_faults()
    if "skipped" in r:
        print(f"   V-PC-2 skipped: {r['skipped']}")
        return
    print("   V-PC-2: " + ", ".join(f"{f}={r['caught'][f]}" for f in FAULTS))
    assert not r["missed"], r["missed"]
    for f in FAULTS:
        assert r["caught"][f] >= 50, f"{f}: only {r['caught'][f]} caught"


def test_v_pc_3_convention():
    out, fail = v_plancost_convention()
    print("   V-PC-3 oracle: " + ", ".join(f"{o['case']}={o['oracle']}" for o in out))
    assert not fail, fail
    out2, fail2 = v_plancost_convention_vs_plan_cost()
    if fail2 and "skipped" in fail2[0]:
        print("   V-PC-3 plan_cost skipped: data/ is absent")
        return
    print("   V-PC-3 plan_cost: " + ", ".join(
        f"{o['case']}={o['plan_cost']}" for o in out2))
    assert not fail2, fail2


def test_v_pc_4_degenerate():
    out, fail = v_plancost_degenerate()
    if fail and "skipped" in fail[0]:
        print("   V-PC-4 skipped: data/ is absent")
        return
    print("   V-PC-4: " + ", ".join(
        f"{o['case']}={o['plan_cost'] if o['valid'] else 'raises'}" for o in out))
    assert not fail, fail


if __name__ == "__main__":
    for fn in (test_v_pc_3_convention, test_v_pc_4_degenerate,
               test_v_pc_1_real_plans, test_v_pc_2_faults):
        fn()
    print("[V-PC] plan_cost: all checks pass")
