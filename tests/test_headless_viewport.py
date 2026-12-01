from types import SimpleNamespace

import pytest

from robodojo_runtime.headless_viewport import headless_viewport_controller


def test_headless_skips_display_only_controller_and_restores_factory():
    calls = []
    def original(env, cfg):
        calls.append((env, cfg))
        raise RuntimeError("missing viewport camera")

    module = SimpleNamespace(ViewportCameraController=original)
    env = SimpleNamespace(sim=SimpleNamespace(has_gui=lambda: False))
    with headless_viewport_controller(module):
        assert module.ViewportCameraController(env, object()) is None
    assert module.ViewportCameraController is original
    assert calls == []


def test_gui_keeps_controller_and_propagates_errors():
    expected = RuntimeError("real viewport failure")
    def original(env, cfg):
        raise expected

    module = SimpleNamespace(ViewportCameraController=original)
    env = SimpleNamespace(sim=SimpleNamespace(has_gui=lambda: True))
    with pytest.raises(RuntimeError, match="real viewport failure") as exc:
        with headless_viewport_controller(module):
            module.ViewportCameraController(env, object())
    assert exc.value is expected
    assert module.ViewportCameraController is original


def test_environment_initialization_error_is_not_hidden():
    original = object()
    module = SimpleNamespace(ViewportCameraController=original)
    with pytest.raises(ValueError, match="sensor error"):
        with headless_viewport_controller(module):
            raise ValueError("sensor error")
    assert module.ViewportCameraController is original


def test_gui_keeps_original_return_value():
    expected = object()
    env = SimpleNamespace(sim=SimpleNamespace(has_gui=lambda: True))
    cfg = object()
    calls = []
    def original(actual_env, actual_cfg):
        calls.append((actual_env, actual_cfg))
        return expected

    module = SimpleNamespace(ViewportCameraController=original)
    with headless_viewport_controller(module):
        assert module.ViewportCameraController(env, cfg) is expected
    assert calls == [(env, cfg)]
    assert module.ViewportCameraController is original
