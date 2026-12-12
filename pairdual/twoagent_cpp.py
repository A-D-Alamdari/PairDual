"""A C++ build of the two-agent search in `twoagent.py`, loaded through ctypes.

This exists to answer one question -- how much of the measured dual time is the
cost of the bound and how much is the cost of writing it in Python -- and not to
replace the reference implementation.  `twoagent.py` stays authoritative: it is
what the published results were produced with, what the exhaustive oracle in
`verify/oracles/` is checked against, and what this file is validated against by
`scripts/52_validate_cpp_pairs.py`.

The library is optional.  `available()` is false when it has not been built, and
every caller is expected to fall back to the Python rather than fail.
"""
from __future__ import annotations

import ctypes
import os

import numpy as np

from .twoagent import LIMIT, OPTIMAL, UNSOLVABLE

_LIB_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                         "build", "libtwoagent.so")
_STATUS = {0: OPTIMAL, 1: LIMIT, 2: UNSOLVABLE}
_lib = None
_csr_cache: dict[int, tuple] = {}


def available() -> bool:
    return _load() is not None


def _load():
    global _lib
    if _lib is None and os.path.exists(_LIB_PATH):
        lib = ctypes.CDLL(_LIB_PATH)
        p_i32 = ctypes.POINTER(ctypes.c_int32)
        lib.solve_pair_c.argtypes = [
            p_i32, p_i32, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, p_i32,
            ctypes.c_int, ctypes.c_int, p_i32,
            ctypes.c_int64,
            p_i32, ctypes.c_int, p_i32, ctypes.c_int,
            ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int64),
        ]
        lib.solve_pair_c.restype = ctypes.c_int
        _lib = lib
    return _lib


def _csr(nbr_list, n):
    """Offsets and neighbors in exactly the order `nbr_list` presents them."""
    key = id(nbr_list)
    got = _csr_cache.get(key)
    if got is not None and got[2] == n:
        return got[0], got[1]
    off = np.zeros(n + 1, dtype=np.int32)
    for i in range(n):
        off[i + 1] = off[i] + len(nbr_list[i])
    dat = np.fromiter((v for i in range(n) for v in nbr_list[i]),
                      dtype=np.int32, count=int(off[n]))
    if len(_csr_cache) >= 4:
        _csr_cache.clear()
    _csr_cache[key] = (off, dat, n)
    return off, dat


def _ptr(a):
    return a.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))


def solve_pair(nbr_list, n, s1, g1, h1, s2, g2, h2, node_limit=10000,
               root_p1=None, root_p2=None):
    """Same signature, same return triple, as `twoagent.solve_pair`."""
    lib = _load()
    if lib is None:
        raise RuntimeError(f"the C++ two-agent library is not built: {_LIB_PATH}")
    off, dat = _csr(nbr_list, n)
    a1 = np.ascontiguousarray(h1, dtype=np.int32)
    a2 = np.ascontiguousarray(h2, dtype=np.int32)
    if root_p1 is not None:
        r1 = np.ascontiguousarray(root_p1, dtype=np.int32)
        p1, l1 = _ptr(r1), len(r1)
    else:
        p1, l1 = None, 0
    if root_p2 is not None:
        r2 = np.ascontiguousarray(root_p2, dtype=np.int32)
        p2, l2 = _ptr(r2), len(r2)
    else:
        p2, l2 = None, 0
    bound = ctypes.c_int64()
    status = ctypes.c_int()
    expansions = ctypes.c_int64()
    lib.solve_pair_c(_ptr(off), _ptr(dat), n, s1, g1, _ptr(a1),
                     s2, g2, _ptr(a2), int(node_limit),
                     p1, l1, p2, l2,
                     ctypes.byref(bound), ctypes.byref(status),
                     ctypes.byref(expansions))
    return bound.value, _STATUS[status.value], expansions.value


def delta(nbr_list, n, s1, g1, h1, d1, s2, g2, h2, d2, node_limit=10000,
          root_p1=None, root_p2=None):
    bound, status, exp = solve_pair(nbr_list, n, s1, g1, h1, s2, g2, h2,
                                    node_limit, root_p1, root_p2)
    if status == UNSOLVABLE:
        return bound, status, exp
    return max(0, bound - (d1 + d2)), status, exp
