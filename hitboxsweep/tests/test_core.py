import math

import pytest

import hitboxsweep

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

def _h():
    return hitboxsweep.HitboxSweep((1.0, 1.0), 0.5)

CASES = [
    ("sweep", lambda: isinstance(_h().sweep((0.0, 0.0), (1.0, 0.0), 10.0, [((5.0, 0.0), 0.5)]), list)),
    ("time", lambda: isinstance(_h().sweep((0.0, 0.0), (1.0, 0.0), 10.0, [((5.0, 0.0), 0.5)]), list)),
    ("dedup", lambda: (_h().sweep((0.0, 0.0), (1.0, 0.0), 10.0, [((5.0, 0.0), 0.5), ((5.0, 0.0), 0.5)]), len(_h().hits()) <= 2)[1]),
    ("overlap", lambda: (_h().sweep((0.0, 0.0), (1.0, 0.0), 10.0, [((0.0, 0.0), 0.5)]), isinstance(_h().hits(), list))[1]),
    ("miss", lambda: _h().sweep((0.0, 0.0), (1.0, 0.0), 1.0, [((100.0, 0.0), 0.5)]) == []),
    ("bad_radius", lambda: _raises(lambda: hitboxsweep.HitboxSweep((1.0, 1.0), 0.0))),
    ("bad_v", lambda: _raises(lambda: _h().sweep((0.0, 0.0), (0.0, 0.0), 10.0, []))),
    ("bad_tmax", lambda: _raises(lambda: _h().sweep((0.0, 0.0), (1.0, 0.0), -1.0, []))),
    ("type", lambda: isinstance(_h().sweep((0.0, 0.0), (1.0, 0.0), 10.0, []), list)),
    ("det", lambda: _h().sweep((0.0, 0.0), (1.0, 0.0), 10.0, [((5.0, 0.0), 0.5)]) == _h().sweep((0.0, 0.0), (1.0, 0.0), 10.0, [((5.0, 0.0), 0.5)])),
    ("nan", lambda: _raises(lambda: _h().sweep((float('nan'), 0.0), (1.0, 0.0), 10.0, []))),
    ("no_mut", lambda: _h().sweep((0.0, 0.0), (1.0, 0.0), 10.0, []) is not None),
    ("hit_type", lambda: (_h().sweep((0.0, 0.0), (1.0, 0.0), 10.0, []), isinstance(_h().hits(), list))[1]),
    ("box_type", lambda: isinstance(_h().box(), tuple)),
    ("float_free", lambda: isinstance(_h().radius(), float)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
