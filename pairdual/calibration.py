"""How much does rho_hat understate rho?

rho_hat = (L - SIC) / (U - SIC) uses a feasible plan's cost U in place of the
optimum C*.  Since U >= C*, rho_hat <= rho, and the gap between them is exactly
what this module measures on instances an optimal solver can close.

When the optimal solver does not close, its own lower bound still brackets the
answer: rho lies in [rho_hat, (L - SIC) / (C_lb - SIC)].
"""
from __future__ import annotations

from .admissible import assert_admissible

from . import optimal, primal
from .bench import load_map, load_scen, make_instance
from .bound import compute_bound
from .filter import candidate_pairs
from .sic import cached_distances, shortest_paths


def calibrate(
    map_name,
    scen_id,
    k,
    node_limit=2000,
    sigma=2,
    opt_time=60.0,
    lacam_time=10.0,
    lns_time=10.0,
    seed=0,
    grid=None,
    family=None,
):
    """L, U and C* for one instance, with rho and rho_hat side by side."""
    grid = grid or load_map(map_name)
    agents = load_scen(map_name, scen_id, family=family)
    starts, goals = make_instance(grid, agents, k)
    dist, _ = cached_distances(grid, map_name, scen_id, k, starts, goals,
                               family=family)
    paths = shortest_paths(grid, dist)
    pairs = candidate_pairs(grid, paths)
    res = compute_bound(
        grid, dist, paths, pairs, node_limit=node_limit, processes=1, sigma=sigma
    )
    U, secs_primal, detail = primal.best(
        grid, map_name, scen_id, k, starts, goals,
        lacam_time=lacam_time, lns_time=lns_time, seed=seed, family=family,
    )
    cstar, clb, secs_opt, solved = optimal.solve(
        grid, map_name, scen_id, k, starts, goals, time_limit=opt_time,
        family=family,
    )

    sic, L = res.sic, res.L
    row = {
        "n_free": grid.n,
        "SIC": sic,
        "L": L,
        "lam": res.lam,
        "beta2": res.beta2,
        "beta2_method": res.beta2_method,
        "n_cardinal_pairs": res.n_cardinal_pairs,
        "binding": res.binding,
        "mdd_bytes": res.mdd_bytes,
        "seconds_mdd": res.seconds_mdd,
        "group_bound": res.group_bound,
        "U": U,
        "U_lacam": detail.get("lacam3"),
        "U_lns": detail.get("mapf-lns2"),
        "C_star": cstar,
        "C_lb": clb,
        "opt_solved": int(bool(solved)),
        "n_candidate_pairs": res.n_candidate_pairs,
        "n_positive_delta": res.n_positive_delta,
        "sum_delta_pairs": res.sum_delta,
        "seconds_dual": round(res.seconds_dual, 2),
        "seconds_primal": round(secs_primal, 2),
        "seconds_opt": round(secs_opt, 2),
    }
    row["congestion"] = round((U - sic) / sic, 6) if sic else ""
    # Section 3, Eq. (gap)
    row["gamma"] = round((U - L) / L, 6) if L > 0 else ""
    row["rho_hat"] = round((L - sic) / (U - sic), 6) if U > sic else 0.0
    if solved and cstar is not None:
        row["rho"] = round((L - sic) / (cstar - sic), 6) if cstar > sic else 1.0
        row["understatement"] = (
            round(row["rho"] / row["rho_hat"], 4) if row["rho_hat"] else ""
        )
        row["U_over_Cstar"] = round(U / cstar, 6) if cstar else ""
    else:
        row["rho"] = ""
        row["understatement"] = ""
        row["rho_upper"] = (
            round((L - sic) / (clb - sic), 6) if clb and clb > sic else ""
        )
    # The shared assertion checks L <= C*, L <= U and SIC <= L, wherever each
    # is known, and raises rather than writing a violating row to the CSV.
    assert_admissible(row, where=f"calibrate {map_name} k={k} scen={scen_id}")
    return row
