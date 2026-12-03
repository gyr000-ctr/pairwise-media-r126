import math

import pytest

import spawnband

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

def _s():
    return spawnband.SpawnBand(2.0, 5.0, 8, 1)

CASES = [
    ("weights", lambda: abs(sum(_s().weights()) - 1.0) < 1e-12),
    ("sample", lambda: len(_s().sample(10)) == 10),
    ("inside", lambda: all(2.0 - 1e-9 <= math.hypot(p[0], p[1]) <= 5.0 + 1e-9 for p in _s().sample(20))),
    ("sectors", lambda: _s().sectors() == 8),
    ("det", lambda: _s().sample(5) == _s().sample(5)),
    ("bad_radius", lambda: _raises(lambda: spawnband.SpawnBand(5.0, 2.0, 8, 1))),
    ("bad_sectors", lambda: _raises(lambda: spawnband.SpawnBand(2.0, 5.0, 0, 1))),
    ("bad_n", lambda: _raises(lambda: _s().sample(0))),
    ("type", lambda: isinstance(_s().sample(3), list)),
    ("nan", lambda: _raises(lambda: spawnband.SpawnBand(float('nan'), 5.0, 8, 1))),
    ("no_mut", lambda: _s().sample(3) is not None),
    ("w_type", lambda: isinstance(_s().weights(), list)),
    ("sec_type", lambda: isinstance(_s().sectors(), int)),
    ("float", lambda: isinstance(_s().weights()[0], float)),
    ("seed_diff", lambda: _s().sample(3) != spawnband.SpawnBand(2.0, 5.0, 8, 2).sample(3)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
