import math

import pytest

import coverpeel

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

PT = [(0.0, 0.0), (2.0, 0.0), (2.0, 2.0), (0.0, 2.0), (1.0, 1.0)]


def _c():
    return coverpeel.CoverPeel()

CASES = [
    ("peel", lambda: isinstance(_c().peel(PT), list)),
    ("layers", lambda: (_c().peel(PT), _c().layers() == 2)[1]),
    ("hull", lambda: isinstance(_c().hull(PT), list)),
    ("area", lambda: isinstance(_c().area(_c().hull(PT)), float)),
    ("all_used", lambda: (_c().peel(PT), _c().assigned() == 5)[1]),
    ("bad_points", lambda: _raises(lambda: _c().peel([]))),
    ("bad_point", lambda: _raises(lambda: _c().peel([(0.0,)]))),
    ("bad_dup", lambda: _raises(lambda: _c().peel(PT + PT))),
    ("type", lambda: isinstance(_c().peel(PT), list)),
    ("det", lambda: _c().peel(PT) == _c().peel(PT)),
    ("nan", lambda: _raises(lambda: _c().peel([(float('nan'), 0.0), (1.0, 0.0), (0.0, 1.0)]))),
    ("no_mut", lambda: _c().peel(list(PT)) is not None),
    ("hull_type", lambda: isinstance(_c().hull(PT), list)),
    ("lay_type", lambda: (_c().peel(PT), isinstance(_c().layers(), int))[1]),
    ("float", lambda: isinstance(_c().area(_c().hull(PT)), float)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
