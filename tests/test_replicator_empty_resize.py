import numpy as np
import pytest
from robodojo_runtime.camera_readiness import read_replicator_annotator, retry_candidate_observation

class NotReady(Exception):
    pass


def make_reader(data, is_2d=True):
    ns = {'data': data, 'params': {'is2DArray': is_2d}, 'cleared': []}
    exec(compile('''
def _resize_data_for_overscan(data, data_params):
    return data.shape[1]
class AnnotatorCache:
    @classmethod
    def clear(cls, annotator_id):
        cleared.append(annotator_id)
    @classmethod
    def get_data(cls, annotator_id):
        return _resize_data_for_overscan(data, params)
''', '/synthetic/omni/replicator/core/scripts/utils/annotator_utils.py', 'exec'), ns)
    return lambda **kw: ns['AnnotatorCache'].get_data(123), ns['cleared']


def invoke(read):
    return read_replicator_annotator(read, device='cpu', camera=['cam'], annotator='rgb', not_ready=NotReady)


def test_only_empty_2d_buffer_is_retryable_and_clears_vendor_cache():
    read, cleared = make_reader(np.empty((0,)))
    with pytest.raises(NotReady, match='empty 2D buffer'):
        invoke(read)
    assert cleared == [123]


@pytest.mark.parametrize('data,is_2d', [(np.ones((3,)), True), (np.empty((0,)), False)])
def test_nonempty_or_non2d_index_errors_propagate(data, is_2d):
    read, cleared = make_reader(data, is_2d)
    with pytest.raises(IndexError, match='tuple index out of range'):
        invoke(read)
    assert not cleared


def test_unrelated_index_error_propagates():
    def read(**kw):
        return [][0]
    with pytest.raises(IndexError):
        invoke(read)


def test_empty_buffer_retry_is_bounded_without_physics_step():
    read, cleared = make_reader(np.empty((0,)))
    renders = []
    with pytest.raises(RuntimeError, match='after 3 attempts'):
        retry_candidate_observation(lambda: invoke(read), lambda: renders.append(1), NotReady, attempts=3)
    assert len(renders) == 2
    assert cleared == [123, 123, 123]
