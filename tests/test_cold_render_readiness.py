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
