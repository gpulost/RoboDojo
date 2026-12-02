# Copyright 2026 The RPent Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import importlib.util
import sys
from types import SimpleNamespace

import pytest

from robodojo_runtime import VENDORED_SOURCE_ROOT, bridge


def test_env_close_releases_recording_capture_and_replicator_in_order(monkeypatch):
    events = []

    class Capture:
        tiled_cameras = [  # noqa: RUF012 - per-test fake class
            SimpleNamespace(
                _render_product_path="/camera/render",
                _annotators={
                    "rgb": SimpleNamespace(detach=lambda paths: events.append(("detach", paths)))
                },
            )
        ]

        def destroy(self):
            events.append("capture")

    env = SimpleNamespace(obs_manager=SimpleNamespace(capture_manager=Capture()))
    facade = object.__new__(bridge.NativeEnv)
    facade.env = env
    facade.app = SimpleNamespace(close=lambda: events.append("app"))
    facade.task_config = {}
    facade._closed = False
    monkeypatch.setattr(
        bridge.NativeEnv,
        "_stop_replicator",
        staticmethod(lambda: events.append("replicator")),
    )
    assert events == []
    facade.close(False)
    facade.close(False)
    assert events == [
        ("detach", ["/camera/render"]),
        "capture",
        "replicator",
        "app",
    ]


def test_capture_manager_owns_its_product_cleanup():
    events = []
    manager = SimpleNamespace(
        per_camera_render_products=True,
        destroy=lambda: events.append("capture"),
    )
    facade = object.__new__(bridge.NativeEnv)
    facade.env = SimpleNamespace(capture_manager=manager)
    facade._close_capture_manager()
    assert events == ["capture"]


def test_task_close_releases_other_owners_after_capture_error(monkeypatch):
    events = []

    class BaseEnv:
        def close(self):
            events.append("base")

    modules = {
        "env.environment.base_env": BaseEnv,
        "env.camera_manager.camera_manager": type("CameraManager", (), {}),
        "env.robot_manager.control_manager": type("ControlSeq", (), {}),
        "env.robot_manager.robot_manager": type("RobotManager", (), {}),
        "env.scene_manager.scene_manager": type("SceneManager", (), {}),
    }
    for name, cls in modules.items():
        monkeypatch.setitem(sys.modules, name, SimpleNamespace(**{cls.__name__: cls}))
    spec = importlib.util.spec_from_file_location(
        "task_env_cleanup", VENDORED_SOURCE_ROOT / "env/environment/task_env.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    env = object.__new__(module.TaskEnv)

    def capture_destroy():
        events.append("capture")
        raise RuntimeError("invalid graph")

    env.capture_manager = SimpleNamespace(destroy=capture_destroy)
    env.camera_manager = SimpleNamespace(destroy=lambda: events.append("camera"))
    env.robot_manager = SimpleNamespace(close=lambda: events.append("robot"))
    env.scene_manager = SimpleNamespace(close=lambda: events.append("scene"))
    with pytest.raises(ExceptionGroup) as error:
        env.close()
    assert str(error.value.exceptions[0]) == "invalid graph"
    assert events == ["capture", "camera", "robot", "scene", "base"]
    events.clear()
    env.capture_manager = None
    env.close()
    assert events == ["camera", "robot", "scene", "base"]


def test_shutdown_clears_stale_syntheticdata_handles_before_replicator_ticks(
    monkeypatch,
):
    stale_handles = ["destroyed-camera-graph"]

    def reset(*, usd):
        assert usd is False  # Render products already destroyed their USD graphs.
        stale_handles.clear()

    def tick():
        assert not stale_handles, "Invalid object in Py_Graph"

    rep = SimpleNamespace(
        orchestrator=SimpleNamespace(
            set_capture_on_play=lambda value: tick(),
            stop=tick,
            wait_until_complete=tick,
        )
    )
    monkeypatch.setitem(sys.modules, "omni", SimpleNamespace(replicator=SimpleNamespace(core=rep)))
    monkeypatch.setitem(sys.modules, "omni.replicator", SimpleNamespace(core=rep))
    monkeypatch.setitem(sys.modules, "omni.replicator.core", rep)
    monkeypatch.setitem(
        sys.modules,
        "omni.syntheticdata",
        SimpleNamespace(SyntheticData=SimpleNamespace(Get=lambda: SimpleNamespace(reset=reset))),
    )
    bridge.NativeEnv._stop_replicator()
