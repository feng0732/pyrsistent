import gc
import os

import pytest


@pytest.fixture(scope='session', params=['pyrsistent._pvector', 'pvectorc'])
def pvector(request):
    if request.param == 'pvectorc' and os.environ.get('PYRSISTENT_NO_C_EXTENSION'):
        pytest.skip('Configured to not run tests for C extension')

    m = pytest.importorskip(request.param)
    if request.param == 'pyrsistent._pvector':
        return m.python_pvector
    return m.pvector


class _Holder(list):
    """A weak reference:able list used to build reference cycles."""
    __slots__ = ('__weakref__',)


def _make_ring(pvector):
    """Three vectors of the same size that share most of their content and
    refer to each other through a holder element, forming a cycle."""
    holder = _Holder([None])
    base = pvector([holder] + list(range(1023)))
    v1 = base.set(500, 'one')
    v2 = base.set(600, 'two')
    v3 = base.set(700, 'three')
    holder[0] = v1
    return holder, v1, v2, v3


def test_many_shared_versions_do_not_make_gc_quadratic(pvector):
    """Traversing the logical elements of every version re-walks shared sub
    trees once per version. Make sure a full collection of a large, heavily
    shared vector is quick."""
    import time

    base = pvector(range(262144))
    versions = [base]
    for i in range(47):
        versions.append(versions[-1].set((i * 7919) % 262144, -i))

    gc.collect()
    gc.disable()
    try:
        start = time.perf_counter()
        gc.collect()
        elapsed = time.perf_counter() - start
    finally:
        gc.enable()

    assert elapsed < 0.05, "full gc took %.1f ms" % (elapsed * 1000)

    # All versions must remain intact.
    expected = list(range(262144))
    for i, version in enumerate(versions[1:]):
        expected[(i * 7919) % 262144] = -i
        assert list(version) == expected


def test_shared_version_reference_cycles_are_collected(pvector):
    """A vector cycle that runs through an element shared by many versions
    must still be collected. Each physical node has to be visited exactly once
    by the gc, otherwise the internal reference accounting goes wrong and the
    whole cycle is leaked."""
    import weakref

    gc.collect()
    rings = [_make_ring(pvector) for _ in range(160)]
    refs = [weakref.ref(part) for ring in rings for part in ring]
    del rings

    gc.collect()

    assert not gc.garbage
    alive = sum(1 for ref in refs if ref() is not None)
    assert alive == 0, "%d of %d objects leaked" % (alive, len(refs))


def test_live_versions_referenced_from_a_cycle_stay_valid(pvector):
    """Objects that are still referenced outside of a cycle must not be
    affected when the cycle is collected."""
    import weakref

    gc.collect()
    rings = [_make_ring(pvector) for _ in range(16)]
    holders = [ring[0] for ring in rings]
    versions = [(ring[1], ring[2], ring[3]) for ring in rings]
    refs = [weakref.ref(ring[0]) for ring in rings]
    del rings

    gc.collect()

    assert all(ref() is not None for ref in refs)
    for holder, (v1, v2, v3) in zip(holders, versions):
        assert holder[0] is v1
        assert v1[500] == 'one' and v2[600] == 'two' and v3[700] == 'three'
        assert v1[0] is holder
        assert len(v1) == 1024
        assert v1 == pvector(v1.tolist())
        assert len(list(v1)) == 1024

    del holders, versions, holder, v1, v2, v3
    gc.collect()
    assert all(ref() is None for ref in refs)


def test_shared_versions_keep_iteration_hash_and_equality(pvector):
    """Structural sharing and gc traversal must not change the observable
    behaviour of a vector."""
    base = pvector(range(2000))
    versions = [base.set(i, -i) for i in range(0, 2000, 100)]

    gc.collect()

    for i, version in enumerate(versions):
        expected = list(range(2000))
        expected[i * 100] = -(i * 100)
        assert list(version) == expected
        assert version == pvector(expected)
        assert hash(version) == hash(pvector(expected))
        assert len(version) == 2000
