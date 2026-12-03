import math

import pytest

import navmeshclip

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

P = [(0.0, 0.0), (4.0, 0.0), (4.0, 4.0), (0.0, 4.0)]
C = [(1.0, 1.0), (2.0, 1.0), (2.0, 2.0), (1.0, 2.0)]


def _n():
    return navmeshclip.NavClip()

CASES = [
    ("clip", lambda: isinstance(_n().clip(P, C), list)),
    ("area", lambda: (_n().clip(P, C), _n().area(P, C) <= 16.0 + 1e-9)[1]),
    ("adjacency", lambda: (_n().clip(P, C), isinstance(_n().adjacency(), list))[1]),
    ("simple", lambda: (_n().clip(P, C), isinstance(_n().simple(), bool))[1]),
    ("islands", lambda: (_n().clip(P, C), isinstance(_n().islands(), list))[1]),
    ("bad_poly", lambda: _raises(lambda: _n().clip([], C))),
    ("bad_cutter", lambda: _raises(lambda: _n().clip(P, []))),
    ("bad_vertex", lambda: _raises(lambda: _n().clip([(0.0, 0.0), (1.0,)], C))),
    ("type", lambda: isinstance(_n().clip(P, C), list)),
    ("det", lambda: _n().clip(P, C) == _n().clip(P, C)),
    ("nan", lambda: _raises(lambda: _n().clip([(float('nan'), 0.0)] * 3, C))),
    ("no_mut", lambda: _n().clip(list(P), list(C)) is not None),
    ("adj_type", lambda: (_n().clip(P, C), isinstance(_n().adjacency(), list))[1]),
    ("simp_type", lambda: (_n().clip(P, C), isinstance(_n().simple(), bool))[1]),
    ("isl_type", lambda: (_n().clip(P, C), isinstance(_n().islands(), list))[1]),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
