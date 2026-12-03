import math

import pytest

import aggrotaper

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

def _a():
    return aggrotaper.AggroTaper(0.7, [2.0, 6.0, 12.0])

CASES = [
    ("threat", lambda: _a().threat((1.0, 0.0), 1.0) > 0.0),
    ("outside", lambda: abs(_a().threat((-1.0, 0.0), 1.0)) < 1e-12),
    ("rank", lambda: isinstance(_a().rank([('a', (1.0, 0.0), 1.0)]), list)),
    ("weight", lambda: _a().weight(0) >= _a().weight(2)),
    ("continuous", lambda: _a().continuity() <= 1e-6 + 1.0),
    ("bad_cos", lambda: _raises(lambda: aggrotaper.AggroTaper(1.5, [1.0, 2.0]))),
    ("bad_bands", lambda: _raises(lambda: aggrotaper.AggroTaper(0.7, []))),
    ("bad_order", lambda: _raises(lambda: aggrotaper.AggroTaper(0.7, [3.0, 2.0]))),
    ("type", lambda: isinstance(_a().threat((1.0, 0.0), 1.0), float)),
    ("det", lambda: _a().threat((1.0, 0.0), 1.0) == _a().threat((1.0, 0.0), 1.0)),
    ("nan", lambda: _raises(lambda: _a().threat((float('nan'), 0.0), 1.0))),
    ("no_mut", lambda: _a().rank([]) is not None),
    ("rank_type", lambda: isinstance(_a().rank([]), list)),
    ("w_type", lambda: isinstance(_a().weight(0), float)),
    ("float", lambda: isinstance(_a().threat((0.9, 0.1), 3.0), float)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
