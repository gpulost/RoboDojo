import importlib.util
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import pytest
import warp as wp


@pytest.fixture
def camera_module(monkeypatch):
    def module(name):
        result = ModuleType(name)
        result.__path__ = []
        monkeypatch.setitem(sys.modules, name, result)
        return result

    isaac = module("isaacsim")
    core = module("isaacsim.core")
    prims = module("isaacsim.core.prims")
    prims.XFormPrim = type("XFormPrim", (), {"__del__": lambda self: None})
    isaac.core, core.prims = core, prims
    omni = module("omni")
    replicator = module("omni.replicator")
    rep_core = module("omni.replicator.core")
    omni.replicator, replicator.core = replicator, rep_core
    path = Path(__file__).resolve().parents[1] / "robodojo_runtime/_source/env/camera_manager/capture/camera_view.py"
    spec = importlib.util.spec_from_file_location("camera_ready_test_module", path)
    result = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, result)
    spec.loader.exec_module(result)
    return result


@pytest.mark.parametrize("tiled", [False, True])
def test_empty_warp_annotator_never_launches_reshape(camera_module, monkeypatch, tiled):
    view = object.__new__(camera_module.CameraView)
    view._tiled_render_product = None
    view.prim_paths = ["/World/envs/env_0/Camera"]
    view._annotators = {"rgba": SimpleNamespace(get_data=lambda **kwargs: wp.empty(0, dtype=wp.uint8, device="cpu"))}
    view.tiled_resolution = (4, 3)
    monkeypatch.setattr(wp, "launch", lambda *args, **kwargs: pytest.fail("empty data reached kernel"))
    with pytest.raises(camera_module.CameraNotReady, match="Camera.*env_0/Camera.*rgb.*empty"):
        view.get_data("rgb", tiled=tiled)


def test_valid_and_malformed_warp_buffers(camera_module):
    validate = camera_module._validate_annotator_data
    good = wp.zeros(48, dtype=wp.uint8, device="cpu")
    validate(good, camera="cam0", annotator="rgb", dtype=wp.uint8, expected_size=48)
    with pytest.raises(ValueError, match="cam0.*rgb.*size=48"):
        validate(good, camera="cam0", annotator="rgb", dtype=wp.float32, expected_size=48)
    with pytest.raises(ValueError, match="cam0.*rgb.*expected at least 49"):
        validate(good, camera="cam0", annotator="rgb", dtype=wp.uint8, expected_size=49)
    with pytest.raises(ValueError, match="cam0.*rgb.*shape"):
        validate(good, camera="cam0", annotator="rgb", dtype=wp.uint8, expected_size=48,
                 tiled=True, tiled_shape=(3, 4, 4))


@pytest.mark.parametrize("tiled", [False, True])
def test_ready_warp_annotator_uses_normal_output_path(camera_module, monkeypatch, tiled):
    view = object.__new__(camera_module.CameraView)
    view._tiled_render_product = None
    view.prim_paths = ["/World/envs/env_0/Camera"]
    view.prims = [object()]
    view.camera_resolution = (4, 3)
    view.tiled_resolution = (4, 3)
    source = wp.zeros((3, 4, 4), dtype=wp.uint8, device="cpu")
    view._annotators = {"rgba": SimpleNamespace(get_data=lambda **kwargs: source)}
    launches = []
    monkeypatch.setattr(wp, "launch", lambda *args, **kwargs: launches.append(kwargs))
    out, info = view.get_data("rgb", tiled=tiled)
    assert info == {}
    assert out.size == (36 if tiled else 48)
    assert len(launches) == (0 if tiled else 1)
    if not tiled:
        assert launches[0]["dim"] == (1, 3, 4)
