"""Shared plumbing for the experiment scripts.

Every runnable script gets: --dry-run, --workers, --out, resume by config hash,
per-instance timeouts, error rows instead of crashes, and a manifest.

Two-phase execution matters for correctness, not just speed.  The dual is
deterministic CPU work, so it is run with instance-level parallelism.  The
primal solvers are anytime and take a *wall-clock* budget, so running several
at once would silently degrade their plans; they are run one at a time.
"""
from __future__ import annotations

import argparse
import csv
import glob
import hashlib
import json
import os
import platform
import signal
import subprocess
import sys
import time
import traceback

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

KEY = "config_hash"


def add_common_args(ap, default_out):
    ap.add_argument("--dry-run", action="store_true",
                    help="print the instance matrix and a measured time estimate")
    ap.add_argument("--dual-workers", "--workers", type=int, dest="workers",
                    default=os.cpu_count(),
                    help="processes for the deterministic dual phase (pairs and "
                         "clusters). The primal phase ignores it and is always "
                         "serial: both solvers take a wall-clock budget, so "
                         "sharing the machine silently degrades their plans. "
                         "--workers is an alias.")
    ap.add_argument("--out", default=os.path.join(ROOT, "results", default_out))
    ap.add_argument("--timeout", type=float, default=7200.0,
                    help="per-instance WALL-CLOCK timeout in seconds (not CPU "
                         "time, so it is a function of machine load)")
    ap.add_argument("--limit", type=int, default=None,
                    help="stop after this many instances (smoke testing)")
    ap.add_argument("--resume", dest="resume", action="store_true", default=True,
                    help="skip config hashes already present in --out (default)")
    ap.add_argument("--no-resume", dest="resume", action="store_false",
                    help="re-run every instance even if --out already has it; "
                         "the rows are appended, not replaced")
    ap.add_argument("--retry-failed", action="store_true",
                    help="also re-run rows already present with status=error or "
                         "status=timeout. Without it those rows are permanent, "
                         "because resume accepts a hash at any status.")
    ap.add_argument("--allow-version-mix", action="store_true",
                    help="permit resuming into a file whose recorded rows were "
                         "produced by a different commit. Refused by default.")
    return ap


def config_hash(job):
    payload = json.dumps(
        {k: v for k, v in sorted(job.items()) if not k.startswith("_")},
        sort_keys=True, default=str,
    )
    return hashlib.sha1(payload.encode()).hexdigest()[:16]


_RETRYABLE = ("error", "timeout")


def load_done(path, retry_failed=False):
    """Config hashes already present in `path`.

    By default any status counts as done, which is why the 39 timeout rows and
    5 error rows in results/ are permanent.  `retry_failed`
    excludes rows whose status is error or timeout, so they are re-run.
    """
    if not path or not os.path.exists(path):
        return set()
    with open(path, newline="") as fh:
        rows = list(csv.DictReader(fh))
    if retry_failed:
        return {r[KEY] for r in rows
                if r.get(KEY) and (r.get("status") or "ok") not in _RETRYABLE}
    return {r[KEY] for r in rows if r.get(KEY)}


def load_rows(path):
    if not path or not os.path.exists(path):
        return []
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


# One run, one process: the runner records its parsed args here once, and every
# Sink it opens afterwards attaches a provenance sidecar without the runner
# having to thread `args` through to each one.
_RUN_CTX = {"args": None, "params": None}


def set_run_context(args, params=None):
    """Record the run's args (and method parameters) for provenance.

    `params` defaults to every parsed argument, which is the full parameter set
    the run used -- including the ones left at their defaults, which are exactly
    the ones a reader cannot recover from the command line.
    """
    _RUN_CTX["args"] = args
    _RUN_CTX["params"] = params if params is not None else dict(vars(args))


def resume_done(args, path=None):
    """Config hashes to skip, after checking the file was made by this code.

    Wraps load_done with the two things a resume needs and did not have:
    --retry-failed, and a refusal to append rows from one commit to rows from
    another.  Returns the set; exits with a message if the versions disagree.
    """
    path = path or args.out
    ok, msg = check_resume_version(path, getattr(args, "allow_version_mix", False))
    if msg:
        print(msg)
    if not ok:
        raise SystemExit(2)
    if not getattr(args, "resume", True):
        return set()
    return load_done(path, getattr(args, "retry_failed", False))


class Sink:
    """Append-only CSV that flushes every row, so a kill loses at most one.

    When a run context has been set (see set_run_context) and the schema has a
    config_hash column, every row written here also gets a row in
    `<out>.provenance.csv` carrying the commit, the dirty flag, the host, the
    worker count, the interpreter and library versions and the full parameter
    set.  Provenance is a sidecar rather than extra columns because this class
    refuses -- correctly -- to append to a file whose header differs from what
    the run writes, so widening the schema would have made every results file
    already on disk un-resumable.
    """

    def __init__(self, path, fields, provenance=True):
        self.path = path
        self.fields = list(fields)
        self.prov = None
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        exists = os.path.exists(path) and os.path.getsize(path) > 0
        # Validate the schema BEFORE creating anything, so that a run
        # rejected for a header mismatch leaves no empty `<out>.provenance.csv`.
        if exists:
            with open(path, newline="") as fh:
                have = next(csv.reader(fh), [])
            if have != self.fields:
                raise SystemExit(
                    f"{path} has columns {have} but this run writes {self.fields}; "
                    "point --out somewhere else or delete the file"
                )
        if provenance and _RUN_CTX["args"] is not None and KEY in self.fields:
            self.prov = ProvenanceSidecar(
                path, _RUN_CTX["args"], _RUN_CTX["params"]
            )
        self.fh = open(path, "a", newline="")
        self.w = csv.DictWriter(self.fh, fieldnames=self.fields, extrasaction="ignore")
        if not exists:
            self.w.writeheader()
            self.fh.flush()

    def write(self, row):
        # Section 5's guarantee, enforced where the rows actually are.  Every
        # runner writes through a Sink, but only some runners call `derive`
        # and only `gate.py` calls `assert_admissible` directly.
        # Checking here reaches every row of every runner, including the
        # dual-only rows that carry SIC and L and no U.
        #
        # A row that failed is not checked: `status` other than `ok` means the
        # instance errored or timed out and its L is absent or partial, and
        # aborting the run on a recorded failure would be wrong.
        if (row.get("status") or "ok") == "ok":
            where = f"Sink({os.path.basename(self.path)})"
            assert_admissible(row, where=where)
            # AND the arithmetic ranges, at the same point and for the same
            # reason.  They are checked here rather than on
            # `tables/*.csv` after the fact.  A row that cannot be right should
            # not reach a file, let alone a table built from it.
            assert_ranges(row, where=where)
        self.w.writerow(row)
        self.fh.flush()
        if self.prov is not None and row.get(KEY):
            self.prov.write(row[KEY])

    def close(self):
        self.fh.close()
        if self.prov is not None:
            self.prov.close()


class _Timeout(Exception):
    pass


def _alarm(_sig, _frm):
    raise _Timeout()


def guarded(fn, job, timeout):
    """Run fn(job), converting timeouts and exceptions into status rows."""
    t0 = time.time()
    if timeout:
        signal.signal(signal.SIGALRM, _alarm)
        signal.setitimer(signal.ITIMER_REAL, timeout)
    try:
        out = fn(job)
        out.setdefault("status", "ok")
    except _Timeout:
        out = {"status": "timeout", "error": f"exceeded {timeout}s"}
    except Exception:
        out = {"status": "error", "error": traceback.format_exc()[-800:].replace("\n", " | ")}
    finally:
        if timeout:
            signal.setitimer(signal.ITIMER_REAL, 0)
    out["seconds_total"] = round(time.time() - t0, 2)
    return out


def _worker(payload):
    fn, job, timeout = payload
    return job[KEY], guarded(fn, job, timeout)


class PrimalBusy(SystemExit):
    pass


# At the root, not under results/: results/ holds measurements, and a lock file
# is runtime state.
_PRIMAL_LOCK_PATH = os.path.join(ROOT, ".primal.lock")
_primal_lock_fh = None


def primal_lock():
    """Take the machine-wide primal lock, or refuse and say why.

    Both primal solvers take a *wall-clock* budget: LaCAM3 and MAPF-LNS2 keep
    improving until -t seconds elapse, so two of them on one machine each get a
    fraction of the cores they were budgeted for and both return worse plans.
    That is not a slowdown, it is a wrong number -- the same instance gives
    rho_hat 0.3229 against 0.4444, identical L, because U differed.
    `instance_primal` must therefore never run concurrently with itself.

    Idempotent within a process; the lock is released when the process exits.
    """
    global _primal_lock_fh
    if _primal_lock_fh is not None:
        return
    import fcntl
    os.makedirs(os.path.dirname(_PRIMAL_LOCK_PATH), exist_ok=True)
    fh = open(_PRIMAL_LOCK_PATH, "a+")
    try:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        fh.seek(0)
        holder = fh.read().strip() or "an unknown process"
        fh.close()
        raise PrimalBusy(
            f"another primal phase is already running on this machine "
            f"({holder}).\n"
            f"  Both solvers take a wall-clock budget, so running two at once "
            f"gives each less machine than it was budgeted and both return a "
            f"worse U -- a wrong number, not a slower one.\n"
            f"  Wait for it to finish, or run a dual-only phase "
            f"(--lacam-time 0 --lns-time 0)."
        )
    fh.seek(0)
    fh.truncate()
    fh.write(f"pid={os.getpid()} script={os.path.basename(sys.argv[0])} "
             f"since={time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}\n")
    fh.flush()
    _primal_lock_fh = fh


def run_phase(jobs, fn, workers, timeout, parallel, on_result):
    """Run `fn` over `jobs`; call on_result(job, result) as each finishes."""
    if not jobs:
        return
    if parallel and getattr(fn, "_serial_only", False):
        raise SystemExit(
            f"{getattr(fn, '__name__', fn)} is wall-clock budgeted and must not "
            f"be run in parallel; run_phase was called with parallel=True. "
            f"See _harness.primal_lock for why."
        )
    if not parallel or workers <= 1 or len(jobs) == 1:
        for job in jobs:
            on_result(job, guarded(fn, job, timeout))
        return
    import multiprocessing as mp

    by_key = {j[KEY]: j for j in jobs}
    ctx = mp.get_context("fork")
    with ctx.Pool(processes=min(workers, len(jobs))) as pool:
        payloads = [(fn, j, timeout) for j in jobs]
        for key, res in pool.imap_unordered(_worker, payloads):
            on_result(by_key[key], res)


def git_commit(path=ROOT):
    try:
        out = subprocess.run(
            ["git", "-C", path, "rev-parse", "HEAD"],
            capture_output=True, text=True, timeout=20,
        )
        return out.stdout.strip() if out.returncode == 0 else "not-a-git-repo"
    except Exception:
        return "unknown"


def git_dirty(path=ROOT):
    """True if the working tree differs from HEAD, None if it cannot be told.

    A commit alone does not identify the code that produced a row, because a
    dirty tree is the ordinary state during development.  The flag is what makes
    `git_commit` mean something.
    """
    try:
        out = subprocess.run(
            ["git", "-C", path, "status", "--porcelain", "--untracked-files=no"],
            capture_output=True, text=True, timeout=20,
        )
        if out.returncode != 0:
            return None
        return bool(out.stdout.strip())
    except Exception:
        return None


# Every external solver the project can invoke.  EECBS is included so that E7's baseline
# lower bound is recorded against a pinned solver (eecbs.py wraps it and
# 29_run_eecbs.py runs it).
EXTERNAL = ("lacam3", "MAPF-LNS2", "CBSH2-RTC", "EECBS")


def code_fingerprint():
    """sha1 over the source that can change a number.

    The commit alone is not enough: a working tree is dirty for most of its
    life, so two runs can share a commit and be different code.  `git_dirty` records THAT the tree differed, never HOW, so it cannot
    tell a resume that two dirty trees disagree.  This can.

    Covers `pairdual/*.py` and `scripts/_harness.py`: the modules whose output
    reaches a row.  Runner scripts are excluded deliberately -- they choose
    which instances to run, not what an instance evaluates to.
    """
    import hashlib
    h = hashlib.sha1()
    files = sorted(glob.glob(os.path.join(ROOT, "pairdual", "*.py")))
    files.append(os.path.join(ROOT, "scripts", "_harness.py"))
    for path in files:
        try:
            with open(path, "rb") as fh:
                h.update(os.path.basename(path).encode())
                h.update(fh.read())
        except OSError:
            h.update(b"<missing>")
    return h.hexdigest()[:16]


def dependency_versions():
    """Exact versions of the libraries that can change a number."""
    import importlib
    out = {"python": sys.version.split()[0]}
    for name in ("numpy", "scipy", "matplotlib"):
        try:
            out[name] = importlib.import_module(name).__version__
        except Exception:
            out[name] = "absent"
    return out


def provenance(args=None):
    """Everything needed to say which code and which machine made a row."""
    return {
        "git_commit": git_commit(),
        "git_dirty": git_dirty(),
        "code_fingerprint": code_fingerprint(),
        "external_commits": {
            name: git_commit(os.path.join(ROOT, "external", name))
            for name in EXTERNAL
            if os.path.isdir(os.path.join(ROOT, "external", name))
        },
        "deps": dependency_versions(),
        "host": platform.node(),
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "workers": getattr(args, "workers", None) if args is not None else None,
        "seed": getattr(args, "seed", None) if args is not None else None,
        "seeds": getattr(args, "seeds", None) if args is not None else None,
    }


PROV_FIELDS = ["config_hash", "written_utc", "git_commit", "git_dirty",
               "code_fingerprint", "host", "workers", "python", "numpy",
               "scipy", "params_json"]


class ProvenanceSidecar:
    """Per-row provenance, written beside the results file.

    It is a sidecar rather than extra columns because `Sink` refuses to append
    to a file whose header differs from what the run writes -- correctly, since
    that is how two schemas end up in one CSV.  Adding provenance columns to the
    primary schema would make every stored results file un-resumable.
    Keyed by config_hash, one row per result row, so the join is exact.
    """

    def __init__(self, out_path, args, params):
        self.path = os.path.splitext(out_path)[0] + ".provenance.csv"
        p = provenance(args)
        self.base = {
            "git_commit": p["git_commit"],
            "git_dirty": p["git_dirty"],
            "code_fingerprint": p["code_fingerprint"],
            "host": p["host"],
            "workers": p["workers"],
            "python": p["deps"]["python"],
            "numpy": p["deps"]["numpy"],
            "scipy": p["deps"]["scipy"],
            "params_json": json.dumps(params, sort_keys=True, default=str),
        }
        self.sink = Sink(self.path, PROV_FIELDS, provenance=False)

    def write(self, config_hash_value):
        self.sink.write({
            KEY: config_hash_value,
            "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            **self.base,
        })

    def close(self):
        self.sink.close()


def check_resume_version(out_path, allow_mix=False):
    """Refuse to resume into a file whose rows came from a different commit.

    The resume key is a hash of the job's parameters and contains no code
    version, so a resume after a code change would mix rows
    from two code versions in one file with nothing recording it.
    The commit is deliberately not part of the key: that would change every
    hash and force every stored row to be recomputed.  Detecting the mix gives
    the same guarantee without that cost.

    Returns (ok, message).  A results file with no sidecar has no recorded
    provenance; that is reported, not refused, so that such files stay usable.
    """
    prov_path = os.path.splitext(out_path)[0] + ".provenance.csv"
    if not os.path.exists(out_path) or os.path.getsize(out_path) == 0:
        return True, ""
    if not os.path.exists(prov_path):
        return True, (
            f"  NOTE: {os.path.basename(out_path)} has rows but no provenance "
            f"sidecar, so the code version behind them is unrecorded and cannot "
            f"be checked. New rows will record theirs."
        )
    rows = load_rows(prov_path)
    seen = {r.get("git_commit", "") for r in rows}
    seen.discard("")
    here = git_commit()
    other = sorted(seen - {here})
    # and the same for the source itself, which is what actually changed
    seen_fp = {r.get("code_fingerprint", "") for r in rows}
    seen_fp.discard("")
    here_fp = code_fingerprint()
    other_fp = sorted(seen_fp - {here_fp}) if seen_fp else []
    if not other and not other_fp:
        return True, ""
    bits = []
    if other:
        bits.append(f"{len(other)} other commit(s): "
                    f"{', '.join(c[:8] for c in other)} (HEAD {here[:8]})")
    if other_fp:
        bits.append(f"{len(other_fp)} other source fingerprint(s): "
                    f"{', '.join(c[:8] for c in other_fp)} (now {here_fp[:8]})")
    msg = (f"  {os.path.basename(out_path)} already holds rows produced by "
           + "; and ".join(bits) + ".")
    if allow_mix:
        return True, msg + " Continuing because --allow-version-mix was given."
    return False, msg + (
        "\n  Resuming would put two code versions in one file with nothing "
        "recording it. Use --out with a new path, or --allow-version-mix if "
        "the mix is intended."
    )


def write_manifest(out_path, args, counts, extra=None):
    p = provenance(args)
    man = {
        "script": os.path.basename(sys.argv[0]),
        "argv": sys.argv[1:],
        "args": {k: v for k, v in vars(args).items()},
        "git_commit": p["git_commit"],
        "git_dirty": p["git_dirty"],
        "external_commits": p["external_commits"],
        "deps": p["deps"],
        "host": p["host"],
        "platform": p["platform"],
        "python": p["deps"]["python"],
        "cpu_count": p["cpu_count"],
        "workers": p["workers"],
        "seed": p["seed"],
        "seeds": p["seeds"],
        "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "counts": counts,
    }
    if extra:
        man.update(extra)
    path = os.path.splitext(out_path)[0] + ".manifest.json"
    with open(path, "w") as fh:
        json.dump(man, fh, indent=2)
    return path


def fmt_hms(seconds):
    seconds = int(max(0, seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h}h{m:02d}m{s:02d}s"


def measure_dual_rate(map_name, scen_id, k, node_limit, sample=250, sigma=2):
    """Seconds per candidate pair, measured on a sample of this instance.

    Used by --dry-run so the wall-clock estimate comes from this machine
    rather than from a guess.  Returns (rate, n_candidate_pairs, seconds_used).
    """
    from pairdual.bench import load_map, load_scen, make_instance
    from pairdual.bound import compute_bound
    from pairdual.filter import candidate_pairs
    from pairdual.sic import cached_distances, shortest_paths

    grid = load_map(map_name)
    agents = load_scen(map_name, scen_id)
    starts, goals = make_instance(grid, agents, k)
    dist, _ = cached_distances(grid, map_name, scen_id, k, starts, goals)
    paths = shortest_paths(grid, dist)
    pairs = candidate_pairs(grid, paths)
    step = max(1, len(pairs) // sample)
    probe = pairs[::step][:sample]
    t0 = time.perf_counter()
    res = compute_bound(
        grid, dist, paths, probe, node_limit=node_limit, processes=1, sigma=sigma
    )
    elapsed = time.perf_counter() - t0
    scale = len(pairs) / max(1, len(probe))
    return (elapsed / max(1, len(probe)), len(pairs), elapsed,
            int(round(res.n_positive_delta * scale)))


# ------------------------------------------------ instance work (10/20/22)

_GRIDS = {}


def get_grid(map_name):
    """Small per-process grid cache; loading Paris_1_256 is not free."""
    g = _GRIDS.get(map_name)
    if g is None:
        from pairdual.bench import load_map
        if len(_GRIDS) >= 2:
            _GRIDS.clear()
        g = _GRIDS[map_name] = load_map(map_name)
    return g


def load_instance(job):
    """The instance a job names, in whichever scenario family it names.

    `scen_family` defaults to scen-random, so a job that names no family uses scen-random; the distance cache keys on the family too, so
    scen-even scenario 1 cannot be served from scen-random scenario 1's cache.
    """
    from pairdual.bench import load_scen, make_instance
    from pairdual.sic import cached_distances, shortest_paths

    family = job.get("scen_family")
    grid = get_grid(job["map"])
    agents = load_scen(job["map"], job["scenario"], family=family)
    starts, goals = make_instance(grid, agents, job["k"])
    dist, _cache = cached_distances(
        grid, job["map"], job["scenario"], job["k"], starts, goals, family=family
    )
    return grid, dist, starts, goals, shortest_paths(grid, dist)


def instance_dual(job):
    """Deterministic phase: SIC, the pairwise cover, and the group family."""
    from pairdual.bound import compute_bound
    from pairdual.filter import candidate_pairs

    grid, dist, _s, _g, paths = load_instance(job)
    pairs = candidate_pairs(grid, paths, dt=job.get("dt", 8), dx=job.get("dx", 4))
    res = compute_bound(
        grid, dist, paths, pairs,
        node_limit=job["node_limit"],
        processes=1,
        sigma=job.get("sigma", 2),
        n_groups=job.get("n_groups"),
        group_node_limit=job.get("group_node_limit"),
        cover_nodes=job.get("cover_nodes"),
        cover_time=job.get("cover_time"),
        theta=job.get("theta", 3),
        # beta_3 is not part of the method's bound; a job must ask for the
        # cluster phase by name, so a runner passing --sigma 3 computes
        # group_bound = 0 rather than a component the text does not define.
        use_beta3=job.get("use_beta3", False),
        # beta_2 is not part of the REPORTED bound and the same rule applies:
        # a job asks for it by name or does not get it.  The default here
        # matches `compute_bound`'s own; `use_beta2: True` reproduces the
        # composition of the stored main-campaign rows.
        #
        # It is read with `.get` and is NOT added to the job dict any runner
        # builds, so `config_hash` is unchanged and a resume still matches
        # every stored row.
        use_beta2=job.get("use_beta2", False),
    )
    return {
        "n_free": grid.n,
        "SIC": res.sic,
        "L": res.L,
        "lam": res.lam,
        "group_bound": res.group_bound,
        # beta_2 and its provenance.  A zero in `beta2` is ambiguous on its own:
        # `beta2_method` ("empty" with `n_cardinal_pairs` 0) is the column that
        # separates "evaluated, found nothing to cover" from "not evaluated",
        # which is why both are written.
        "beta2": res.beta2,
        "beta2_method": res.beta2_method,
        "n_cardinal_pairs": res.n_cardinal_pairs,
        "binding": res.binding,
        "mdd_bytes": res.mdd_bytes,
        "seconds_mdd": res.seconds_mdd,
        "n_groups": res.n_groups,
        "n_candidate_pairs": res.n_candidate_pairs,
        "n_evaluated": res.n_evaluated,
        "n_positive_delta": res.n_positive_delta,
        "n_hit_node_limit": res.n_hit_node_limit,
        "n_group_hit_node_limit": res.n_group_hit_node_limit,
        "sum_delta_pairs": res.sum_delta,
        "sum_delta_groups": res.sum_delta_groups,
        "max_delta": res.max_delta,
        "cover_method": res.cover_method,
        # Record of the deferred-pair rule of Section 4.  `n_hit_node_limit`
        # counts truncations at the FIRST pass, before deferral; the columns
        # below record how many of those were raised at 2 N_max, and by how much.
        "n_deferred": res.n_deferred,
        "n_deferred_raised": res.n_deferred_raised,
        "sum_deferred_gain": res.sum_deferred_gain,
        "seconds_dual": round(res.seconds_dual, 2),
        "seconds_groups": round(res.seconds_groups, 2),
    }


def instance_primal(job):
    """Wall-clock-budgeted phase: never run this concurrently with itself.

    Enforced, not merely documented: `_serial_only` makes run_phase refuse a
    parallel call, and primal_lock() makes a second process on this machine
    refuse too.
    """
    from pairdual import primal

    primal_lock()
    grid, _dist, starts, goals, _paths = load_instance(job)
    U, secs, detail = primal.best(
        grid, job["map"], job["scenario"], job["k"], starts, goals,
        lacam_time=job.get("lacam_time", 60.0),
        lns_time=job.get("lns_time", 60.0),
        seed=job.get("seed", 0),
        family=job.get("scen_family"),
    )
    return {
        "U": U,
        "U_lacam": detail.get("lacam3"),
        "U_lns": detail.get("mapf-lns2"),
        "primal_source": "mapf-lns2" if detail.get("mapf-lns2") == U else "lacam3",
        "primal_note": "; ".join(
            f"{k}: {v}" for k, v in detail.items() if k.endswith("_error")
        )[:300],
        "seconds_primal": round(secs, 2),
    }


instance_primal._serial_only = True


from pairdual.admissible import (  # noqa: F401  re-exported
    AdmissibilityViolation, assert_admissible, RangeViolation, assert_ranges,
)


def derive(row):
    """rho_hat, gamma and the congestion axis, from SIC / L / U in the row.

    The assertion comes FIRST, on the whole row.  `assert_admissible` checks
    each inequality only where its own inputs are present, so this reaches a
    dual-only row -- SIC and L and no U, which is what every dual phase writes
    -- and checks SIC <= L on it, and it picks up C_star when the row carries
    one.  The call sits ABOVE the early return below, so the
    one check needing neither U nor C* is never skipped.
    """
    assert_admissible(row, where="derive")
    sic, L, U = row.get("SIC"), row.get("L"), row.get("U")
    if None in (sic, L, U) or "" in (sic, L, U):
        return row
    sic, L, U = int(sic), int(L), int(U)
    # Section 3, Eq. (gap): gamma(b) = (U(b) - L(b)) / L(b), for L(b) > 0.
    # Section 3 defines it and every reported gap is supposed to carry it.
    row["gamma"] = round((U - L) / L, 6) if L > 0 else ""
    gap = U - sic
    row["congestion"] = round(gap / sic, 6) if sic else ""
    row["rho_hat"] = round((L - sic) / gap, 6) if gap > 0 else 0.0
    for name, key in (("ceiling_pairs", "sum_delta_pairs"),
                      ("ceiling_groups", "sum_delta_groups")):
        v = row.get(key)
        row[name] = round(int(v) / gap, 6) if gap > 0 and v not in (None, "") else ""
    return row


# ------------------------------------------------------- time estimation

def history(results_dir=None):
    """Measured per-instance seconds from every results CSV on disk.

    Keyed by (map, k, sigma); each entry keeps the medians actually observed.
    This is what --dry-run extrapolates from, so estimates get better after
    every real run rather than being guesses.
    """
    import statistics
    results_dir = results_dir or os.path.join(ROOT, "results")
    acc = {}
    if not os.path.isdir(results_dir):
        return {}
    for fn in sorted(os.listdir(results_dir)):
        if not fn.endswith(".csv"):
            continue
        for r in load_rows(os.path.join(results_dir, fn)):
            if r.get("status") not in (None, "", "ok") or not r.get("map"):
                continue
            # Only single-process dual rows are comparable: the feasibility gate
            # measured wall clock with 30 internal workers, which would make
            # any per-instance rate derived from it meaningless.
            if r.get("dual_processes") != "1":
                continue
            try:
                key = (r["map"], int(r["k"]), int(r.get("sigma") or 2))
            except (KeyError, ValueError):
                continue
            e = acc.setdefault(key, {})
            for col in ("seconds_dual", "seconds_groups", "seconds_primal",
                        "n_candidate_pairs", "n_positive_delta", "n_groups"):
                v = r.get(col)
                if v not in (None, ""):
                    try:
                        e.setdefault(col, []).append(float(v))
                    except ValueError:
                        pass
    return {k: {c: statistics.median(v) for c, v in e.items()} for k, e in acc.items()}


def _global_rates(hist):
    """Fallback rates: seconds per candidate pair, and seconds per group.

    Both are per single process, so they combine with the per-instance dual
    times the same way.  The group rate only exists once a sigma > 2 run has
    actually happened -- until then it is None and the caller must say so
    rather than quietly estimating zero.
    """
    pair_rates, group_rates = [], []
    for (_m, _k, s), e in hist.items():
        if e.get("n_candidate_pairs"):
            pair_rates.append(e.get("seconds_dual", 0) / e["n_candidate_pairs"])
        if s > 2 and e.get("n_groups") and e.get("seconds_groups"):
            group_rates.append((s, e["seconds_groups"] / e["n_groups"]))
    med = lambda xs: sorted(xs)[len(xs) // 2] if xs else None
    return med(pair_rates), group_rates


def group_rate_for(sigma, group_rates):
    """Measured seconds per group at this sigma, else the nearest measured one."""
    if not group_rates:
        return None, None
    exact = [r for s, r in group_rates if s == sigma]
    if exact:
        return sorted(exact)[len(exact) // 2], f"measured at sigma={sigma}"
    s, r = min(group_rates, key=lambda t: abs(t[0] - sigma))
    return r, f"measured at sigma={s}"


def estimate_dual_seconds(map_name, k, sigma, hist, measure=None):
    """(single-process seconds, provenance) for one instance's dual phase.

    Wall clock for a whole run is this divided by --workers, because the dual
    phase is parallel across instances; the primal phase is not.
    """
    e = hist.get((map_name, k, sigma))
    if e and "seconds_dual" in e:
        return e.get("seconds_dual", 0) + e.get("seconds_groups", 0), "measured"
    same_map = [(kk, ss, ee) for (mm, kk, ss), ee in hist.items()
                if mm == map_name and "seconds_dual" in ee]
    if same_map:
        kk, ss, ee = min(same_map, key=lambda t: abs(t[0] - k))
        scale = (k / kk) ** 2 if kk else 1.0  # candidate pairs grow ~ k^2
        base = ee.get("seconds_dual", 0) * scale
        grp = ee.get("seconds_groups", 0) * scale
        if sigma == 2:
            return base, f"scaled from k={kk} sigma={ss}"
        if grp == 0:
            _pr, grs = _global_rates(hist)
            gr, how = group_rate_for(sigma, grs)
            if gr is None:
                return base, f"scaled from k={kk}; GROUP PHASE UNMEASURED"
            ub = _max_groups(k, sigma, ee.get("n_positive_delta", 0) * scale)
            return base + gr * ub, f"scaled from k={kk}, group upper bound ({how})"
        return base + grp, f"scaled from k={kk} sigma={ss}"
    if measure is not None:
        rate, n_pairs, _used, n_pos = measure
        if sigma == 2:
            return rate * n_pairs, "sampled rate x exact pair count"
        _pr, grs = _global_rates(hist)
        gr, how = group_rate_for(sigma, grs)
        if gr is None:
            return rate * n_pairs, "sampled rate; GROUP PHASE UNMEASURED"
        ub = _max_groups(k, sigma, n_pos)
        return rate * n_pairs + gr * ub, f"sampled rate + group upper bound ({how})"
    return None, "no measurement available"


def _max_groups(k, sigma, n_positive):
    """Upper bound on how many disjoint groups the greedy can form.

    Groups are vertex-disjoint and seeded from a positive edge, so there are at
    most k // sigma of them and at most one per positive edge.  The real count
    is typically two to three times smaller, which is the direction a schedule
    estimate should err in.
    """
    return int(max(1, min(k // max(2, sigma), max(1, n_positive))))
