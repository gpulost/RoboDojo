import random

import pytest

from robodojo_runtime.camera_readiness import read_replicator_annotator, retry_candidate_observation


class CameraNotReady(RuntimeError):
    pass


def failing_overscan(filename):
    namespace = {}
    exec(compile('def _resize_data_for_overscan():\n    return None - None\n', filename, 'exec'), namespace)
    return lambda **kwargs: namespace['_resize_data_for_overscan']()


def read(fn):
    return read_replicator_annotator(fn, device='cuda', camera=['/camera'],
                                     annotator='rgb', not_ready=CameraNotReady)


def test_exact_replicator_overscan_failure_is_retryable():
    fn = failing_overscan('/opt/omni.replicator.core/omni/replicator/core/scripts/utils/annotator_utils.py')
    with pytest.raises(CameraNotReady, match='overscan metadata') as exc:
        read(fn)
    assert isinstance(exc.value.__cause__, TypeError)


@pytest.mark.parametrize('filename', ['/tmp/annotator_utils.py', '/tmp/other.py'])
def test_same_type_error_from_other_code_is_not_reclassified(filename):
    with pytest.raises(TypeError, match='NoneType'):
        read(failing_overscan(filename))


def test_other_type_error_from_replicator_is_not_reclassified():
    namespace = {}
    exec(compile('def _resize_data_for_overscan():\n    return 1 + "bad"\n',
                 '/opt/omni.replicator.core/omni/replicator/core/scripts/utils/annotator_utils.py', 'exec'), namespace)
    with pytest.raises(TypeError, match='unsupported operand'):
        read(lambda **kwargs: namespace['_resize_data_for_overscan']())


def test_retry_only_unready_then_succeeds_without_rng_or_physics():
    events = []
    generator = random.Random(123)
    rng_before = generator.getstate()
    calls = iter([CameraNotReady('not ready'), CameraNotReady('still not ready'), 'frame'])
    def read_frame():
        events.append('read')
        value = next(calls)
        if isinstance(value, Exception):
            raise value
        return value
    assert retry_candidate_observation(read_frame, lambda: events.append('render'), CameraNotReady) == 'frame'
    assert events == ['read', 'render', 'read', 'render', 'read']
    assert generator.getstate() == rng_before


def test_success_has_no_extra_render_and_unknown_error_propagates():
    events = []
    assert retry_candidate_observation(lambda: 'frame', lambda: events.append('render'), CameraNotReady) == 'frame'
    assert events == []
    with pytest.raises(ValueError, match='bad sensor'):
        retry_candidate_observation(lambda: (_ for _ in ()).throw(ValueError('bad sensor')),
                                    lambda: events.append('render'), CameraNotReady)
    assert events == []


def test_permanent_unready_is_bounded_and_chained():
    events = []
    def fail():
        events.append('read')
        raise CameraNotReady('empty')
    with pytest.raises(RuntimeError, match='after 3 attempts') as exc:
        retry_candidate_observation(fail, lambda: events.append('render'), CameraNotReady, attempts=3)
    assert isinstance(exc.value.__cause__, CameraNotReady)
    assert events == ['read', 'render', 'read', 'render', 'read']
