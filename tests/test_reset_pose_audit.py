from types import SimpleNamespace
import pytest
from robodojo_runtime.shared_world import SharedWorld


def fake_world(enabled):
    w = SharedWorld.__new__(SharedWorld)
    w.task_config = {'reset_audit_debug': enabled}
    w.env = SimpleNamespace(num_envs=2)
    w._require_initialized = lambda: None
    return w


def test_pose_audit_is_opt_in_and_rejects_invalid_lanes():
    with pytest.raises(RuntimeError, match='disabled'):
        fake_world(False).audit_pose_snapshot([0])
    for lanes in ([], [-1], [2], [0, 0], [True]):
        with pytest.raises(ValueError, match='invalid audit'):
            fake_world(True).audit_pose_snapshot(lanes)
