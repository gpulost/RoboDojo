import sys
from types import SimpleNamespace

import pytest

from robodojo_runtime import bridge, kit_readiness, shared_world


@pytest.mark.parametrize("seconds", [True, False, 0, -0.1, float("nan"), float("inf"), "10"])
def test_timeout_requires_finite_positive_seconds(seconds):
    with pytest.raises(ValueError, match="shared_world_kit_ready_timeout_s"):
        kit_readiness.readiness_timeout({"shared_world": True, "shared_world_kit_ready_timeout_s": seconds})


def test_timeout_is_opt_in_and_requires_shared_world():
    assert kit_readiness.readiness_timeout({}) is None
    assert kit_readiness.readiness_timeout({"shared_world": True, "shared_world_kit_ready_timeout_s": None}) is None
    assert kit_readiness.readiness_timeout({"shared_world": True, "shared_world_kit_ready_timeout_s": 0.5}) == 0.5
    with pytest.raises(ValueError):
        kit_readiness.readiness_timeout({"shared_world_kit_ready_timeout_s": 1})


@pytest.mark.parametrize("delays", [0, 3])
def test_ready_pumps_only_the_required_updates(delays):
    updates = []
    app = SimpleNamespace(is_app_ready=lambda: len(updates) == delays, update=lambda: updates.append(True))
    kit_readiness.wait_for_kit_ready(SimpleNamespace(app=app), 1)
    assert len(updates) == delays


@pytest.mark.parametrize("late_ready", [False, True])
def test_deadline_rejects_late_update(monkeypatch, late_ready):
    elapsed = 0.0

    def update():
        nonlocal elapsed
        elapsed = 2.0

    monkeypatch.setattr(kit_readiness.time, "monotonic", lambda: elapsed)
    app = SimpleNamespace(is_app_ready=lambda: elapsed > 0 and late_ready, update=update)
    with pytest.raises(kit_readiness.KitReadinessError, match="1s expired after 1 updates"):
        kit_readiness.wait_for_kit_ready(SimpleNamespace(app=app), 1)


@pytest.mark.parametrize("fault", ["value", "query", "update"])
def test_invalid_or_failed_kit_query_never_proceeds(fault):
    def fail():
        raise OSError(fault)
    app = SimpleNamespace(is_app_ready=fail if fault == "query" else (lambda: None if fault == "value" else False),
                          update=fail)
    with pytest.raises(kit_readiness.KitReadinessError) as caught:
        kit_readiness.wait_for_kit_ready(SimpleNamespace(app=app), 60)
    assert isinstance(caught.value.__cause__, TypeError if fault == "value" else OSError)


@pytest.mark.parametrize("candidate", [True, False])
def test_owned_startup_sends_error_before_fast_shutdown(monkeypatch, candidate):
    events = []
    config = {
        "task_name": "fixture",
        "shared_world": True,
        "shared_world_reset_mode": "reset_dr_fast",
        "shared_world_kit_ready_timeout_s": 1,
    }
    app = SimpleNamespace(app=SimpleNamespace(is_app_ready=lambda: None))

    class Launcher:
        @staticmethod
        def add_app_launcher_args(parser):
            pass

        def __init__(self, args):
            self.app = app

    monkeypatch.setitem(sys.modules, "isaaclab.app", SimpleNamespace(AppLauncher=Launcher))
    monkeypatch.setattr(bridge, "bind_shared_gpu", lambda *args: None)
    monkeypatch.setattr(bridge.NativeEnv, "close", lambda self, clear: events.append("close-fast-kit"))
    monkeypatch.setattr(bridge, "_build_env_cfg", lambda *a: pytest.fail("invalid Kit reached task scene"))
    conn = SimpleNamespace(send=events.append, close=lambda: events.append("disconnect"))
    if candidate:
        shared_world._candidate_worker(conn, config, [None], [0], None)
    else:
        bridge._worker(conn, config, 1)
    assert events[0][0] == ("error" if candidate else False)
    assert "KitReadinessError" in events[0][1] and "NoneType" in events[0][1]
    assert events[1:] == ["disconnect", "close-fast-kit"]
