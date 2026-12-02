import sys
from types import ModuleType, SimpleNamespace
import pytest
from robodojo_runtime import shared_world


def world_with_frames(monkeypatch, fail=False):
    module = ModuleType('env.camera_manager.capture.camera_view')
    class CameraNotReady(Exception):
        pass
    module.CameraNotReady = CameraNotReady
    monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setattr(shared_world, '_training_observation', lambda raw, instruction: raw['frame'])
    calls = []
    class Obs:
        def get_obs(self, env_idx_list):
            calls.append(tuple(env_idx_list))
            if fail: raise CameraNotReady('empty')
            return {i: {'frame': len(calls), 'instruction': ''} for i in env_idx_list}
    world = object.__new__(shared_world.SharedWorld)
    world._per_camera = False
    world._cold_tiled_capture_pending = True
    world._last_obs = [None, None]
    world.env = SimpleNamespace(render=lambda: None, obs_manager=Obs())
    return world, calls


def test_cold_capture_returns_warmed_frame_once_without_touching_peer(monkeypatch):
    world, calls = world_with_frames(monkeypatch)
    world._capture([0])
    assert len(calls) == 64 and all(c == (0,) for c in calls)
    assert world._last_obs == [64, None]
    world._capture([1])
    assert len(calls) == 65 and world._last_obs == [64, 65]


def test_cold_capture_failure_does_not_publish_or_clear_pending(monkeypatch):
    world, calls = world_with_frames(monkeypatch, fail=True)
    with pytest.raises(RuntimeError, match='Camera was not ready'):
        world._capture([0])
    assert len(calls) == shared_world._CAMERA_READY_ATTEMPTS
    assert world._last_obs == [None, None] and world._cold_tiled_capture_pending


def test_cold_warmup_all_64_frames_share_parent_rpc_deadline(monkeypatch):
    world, calls = world_with_frames(monkeypatch)
    clock = SimpleNamespace(now=0.0)
    monkeypatch.setattr(shared_world.time, 'monotonic', lambda: clock.now)
    world.task_config = {'shared_world_camera_timeout_s': 180}
    world._rpc_deadline = 10.0
    def render(): clock.now += 2.0
    world.env.render = render
    with pytest.raises(RuntimeError, match='RPC deadline exceeded'):
        world._capture([0])
    assert len(calls) == 5 and clock.now == 10.0
    assert world._last_obs == [None, None] and world._cold_tiled_capture_pending


def test_warm_reset_pending_discards_first_capture_without_touching_peer(monkeypatch):
    world, calls = world_with_frames(monkeypatch)
    world._cold_tiled_capture_pending = False
    world.task_config = {'shared_world_warm_reset_extra_captures': 1}
    world._warm_reset_pending = {0}
    world._last_obs = ['old-reset', 'peer']
    world._capture([1])
    assert calls == [(1,), (1,)] and world._warm_reset_pending == {0}
    world._capture([0])
    assert calls == [(1,), (1,), (0,), (0,)]
    assert world._last_obs == [4, 2]
    assert world._warm_reset_pending == set()
    world._capture([0])
    assert len(calls) == 5


def test_warm_reset_failed_second_capture_keeps_pending_and_prior_observation(monkeypatch):
    world, calls = world_with_frames(monkeypatch)
    module = sys.modules['env.camera_manager.capture.camera_view']
    world._cold_tiled_capture_pending = False
    world.task_config = {'shared_world_warm_reset_extra_captures': 1}
    world._warm_reset_pending = {0}
    world._last_obs = ['before', 'peer']
    def read(env_idx_list):
        calls.append(tuple(env_idx_list))
        if len(calls) > 1:
            raise module.CameraNotReady('empty')
        return {0: {'frame': 1, 'instruction': ''}}
    world.env.obs_manager.get_obs = read
    with pytest.raises(RuntimeError, match='Camera was not ready'):
        world._capture([0])
    assert world._warm_reset_pending == {0}
    assert world._last_obs == ['before', 'peer']


@pytest.mark.parametrize('value', [-1, 9, True, 1.0, '1'])
def test_warm_reset_extra_capture_rejects_invalid_config(value):
    with pytest.raises(ValueError, match='must be an integer'):
        shared_world._warm_reset_extra_captures({'shared_world_warm_reset_extra_captures': value})


def test_warm_reset_capture_defaults_off():
    assert shared_world._warm_reset_extra_captures({}) == 0


def test_warm_reset_get_obs_preserves_terminal_latch(monkeypatch):
    world, calls = world_with_frames(monkeypatch)
    world._cold_tiled_capture_pending = False
    world.task_config = {'shared_world_warm_reset_extra_captures': 1}
    world._warm_reset_pending = {0}
    world._last_obs = ['before-reset', 'terminal-latched']
    world._initialized = [True, True]
    world.env.num_envs = 2
    world._terminated = [False, True]
    world._truncated = [False, False]
    world._closed = False
    world._usable = True
    assert world.get_obs() == [2, 'terminal-latched']
    assert calls == [(0,), (0,)]


def test_extra_capture_applies_at_nonterminal_and_terminal_boundaries(monkeypatch):
    world, calls = world_with_frames(monkeypatch)
    world._cold_tiled_capture_pending = False
    world.task_config = {'shared_world_capture_extra_reads': 1}
    world._last_obs = ['initial', 'terminal-latched']
    # An ordinary active-lane capture and a later terminal capture both return
    # the second successful read, never advance physics, and leave the peer.
    world._capture([0])
    assert world._last_obs == [2, 'terminal-latched']
    world._capture([0])
    assert world._last_obs == [4, 'terminal-latched']
    assert calls == [(0,), (0,), (0,), (0,)]


def test_eight_reads_with_prestart_flag_preserve_peer_and_warm_boundary(monkeypatch):
    world, calls = world_with_frames(monkeypatch)
    world._cold_tiled_capture_pending = False
    world.task_config = {'shared_world_capture_extra_reads': 7,
                         'shared_world_warm_reset_extra_captures': 1,
                         'shared_world_prestart_candidate': True}
    world._warm_reset_pending = {0}
    world._last_obs = ['old', 'peer-latched']
    world._capture([0])
    assert calls == [(0,)] * 8
    assert world._last_obs == [8, 'peer-latched']
    assert world._warm_reset_pending == set()
    world._capture([0])
    assert calls == [(0,)] * 16
    assert world._last_obs == [16, 'peer-latched']


@pytest.mark.parametrize('value', [-1, 9, True, 1.0, '1'])
def test_global_extra_capture_rejects_invalid_config(value):
    with pytest.raises(ValueError, match='must be an integer'):
        shared_world._step_extra_captures({'shared_world_capture_extra_reads': value})


def test_global_extra_capture_defaults_off():
    assert shared_world._step_extra_captures({}) == 0
