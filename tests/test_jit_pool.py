import random
import pytest
from robodojo_runtime.jit_pool import plan_pool


def test_bounded_pool_evicts_only_unrequested_and_keeps_order():
    assert plan_pool(('a','b','c'), ('c','d'), 3) == (('a',), ('d',))
    assert plan_pool(('a','b','c'), ('c','b'), 3) == ((), ())
    assert plan_pool(('a','b','c'), ('d','e','f'), 3) == (('a','b','c'), ('d','e','f'))


def test_bounded_pool_rejects_invalid_capacity_and_duplicate_layout():
    for bad in (0,-1,True,1.2):
        with pytest.raises(ValueError): plan_pool([], [], bad)
    with pytest.raises(ValueError): plan_pool([], ['a','b'], 1)
    with pytest.raises(ValueError): plan_pool([], ['a','a'], 2)


def test_random_55_layout_schedule_never_changes_or_exceeds_capacity():
    rng=random.Random(20261202)
    # Each layout has its own overlapping identities, comparable to the full catalog.
    layouts=[tuple((i*7+j)%181 for j in range(11)) for i in range(55)]
    before=rng.getstate(); picks=[rng.randrange(55) for _ in range(1000)]
    rng.setstate(before); pool={}; selected=[]
    for _ in picks:
        pick=rng.randrange(55); selected.append(pick); desired=layouts[pick]
        evicted,missing=plan_pool(pool,desired,16)
        for k in evicted: del pool[k]
        for k in missing: pool[k]=object()
        for k in desired: pool[k]=pool.pop(k)
        assert len(pool)<=16 and all(k in pool for k in desired)
    assert selected==picks and set(picks)==set(range(55))
