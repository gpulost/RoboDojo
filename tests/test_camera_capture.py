import importlib.util
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import numpy as np
from omegaconf import OmegaConf
import pytest


CAPTURE_SOURCE = (
    Path(__file__).parents[1] / "robodojo_runtime" / "_source" / "env" / "camera_manager" / "capture"
)


@pytest.fixture
def camera_runtime(monkeypatch):
    """Run the real capture manager and CameraView with CPU arrays and fake Replicator products."""
    state = SimpleNamespace(
        products={}, events=[], writes=[], epoch=0, info={}, fail_attach=None, fail_detach=None
    )
    cpu_device = SimpleNamespace(is_cuda=False)

    def module(name, **attributes):
        result = ModuleType(name)
        result.__dict__.update(attributes)
        monkeypatch.setitem(sys.modules, name, result)
        return result

    def load(file):
        spec = importlib.util.spec_from_file_location(f"test_runtime_{file}", CAPTURE_SOURCE / f"{file}.py")
        result = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(result)
        return result

    class Array:
        def __init__(self, values=None, **kwargs):
            self.values = values
            self.device = cpu_device

        @property
        def shape(self):
            return self.values.shape

        @property
        def size(self):
            return self.values.size

        @property
        def dtype(self):
            return self.values.dtype.type

        def flatten(self):
            return Array(self.values.flatten())

        def numpy(self):
            return self.values

    def launch(*, kernel, dim, inputs, device):
        source, target, height, width, channels, _, tiles_x, _ = inputs
        state.writes.append(target)
        atlas = source.values.reshape(-1, tiles_x * width, channels)
        for lane in range(dim[0]):
            y, x = divmod(lane, tiles_x)
            target.values[lane] = atlas[y * height:(y + 1) * height, x * width:(x + 1) * width]

    module(
        "warp", array=Array, uint8=np.uint8, float32=np.float32, uint32=np.uint32,
        kernel=lambda function: function, overload=lambda *args: None, launch=launch,
        zeros=lambda shape, dtype, **kwargs: Array(np.zeros(shape, dtype=dtype)),
    )

    class Product:
        def __init__(self, cameras, tile_resolution, name):
            self.cameras = cameras
            self.resolution = tile_resolution
            self.path = f"/products/{name}_{len(state.products)}"
            state.products[self.path] = self
            state.events.append(("create", self.path))

        def destroy(self):
            state.events.append(("destroy", self.path))

    class Annotator:
        def __init__(self, kind, **kwargs):
            self.kind = kind

        def attach(self, path):
            self.product = state.products[path]
            state.events.append(("attach", path, self.kind))
            if state.fail_attach == (len(state.products), self.kind):
                raise RuntimeError("annotator setup failed")

        def detach(self, paths):
            assert paths == [self.product.path]
            state.events.append(("detach", self.product.path, self.kind))
            if state.fail_detach == (self.product.path, self.kind):
                raise RuntimeError("annotator graph was removed")

        def get_data(self, *, device):
            width, height = self.product.resolution
            lanes = len(self.product.cameras)
            rows = round(lanes**0.5)
            cols = (lanes + rows - 1) // rows
            channels, dtype = {
                "rgb": (4, np.uint8),
                "distance_to_image_plane": (1, np.float32),
                "semantic_segmentation": (1, np.uint32),
            }[self.kind]
            atlas = np.zeros((rows * height, cols * width, channels), dtype=dtype)
            for index, prim in enumerate(self.product.cameras):
                lane, camera = map(int, prim.split("/")[-2:])
                y, x = divmod(index, cols)
                atlas[y * height:(y + 1) * height, x * width:(x + 1) * width] = (
                    10 * lane + camera + state.epoch
                )
            state.info.update(product=self.product.path, epoch=state.epoch)
            return {"data": Array(atlas), "info": state.info}

    core = module(
        "omni.replicator.core", create=SimpleNamespace(render_product_tiled=Product),
        AnnotatorRegistry=SimpleNamespace(get_annotator=Annotator),
    )
    omni = module("omni")
    omni.replicator = module("omni.replicator", core=core)

    class XFormPrim:
        def __init__(self, *, prim_paths_expr, name, **kwargs):
            self.prims = self.prim_paths = prim_paths_expr
            self.name = name

    module("isaacsim.core.prims", XFormPrim=XFormPrim)
    module("env.environment.isaac.isaac_rl_env", IsaacRLEnv=object)
    module("env.camera_manager.camera_manager", CameraManager=object)
    monkeypatch.setitem(
        sys.modules, "env.camera_manager.capture.camera_view", load("camera_view")
    )
    return load("tiled_capture_manager").TiledCaptureManager, state


def cameras():
    return [
        [SimpleNamespace(prim_path=f"/cameras/{lane}/{camera}", _resolution=(4, 2)) for camera in range(2)]
        for lane in range(3)
    ]


def make_manager(camera_runtime, per_camera):
    manager_class, state = camera_runtime
    camera_manager = SimpleNamespace(cameras=cameras(), camera_names=[["head", "wrist"]] * 3)
    config = OmegaConf.create({
        "annotator": {
            "common": {"enabled": True, "color": {"type": "rgb"}, "depth": {"type": "depth"}},
            "wrist": {
                "enabled": True,
                "depth": {"type": "distance_to_image_plane"},
                "color": {"type": "rgba"},
                "labels": {"type": "semantic_segmentation"},
            },
        },
    })
    manager = manager_class(3, config, camera_manager, "cpu", per_camera_render_products=per_camera)
    manager.initialize(object())
    return manager, state


@pytest.mark.parametrize("per_camera", [False, True])
def test_capture_products_order_shapes_and_frame_ownership(camera_runtime, per_camera):
    manager, state = make_manager(camera_runtime, per_camera)
    manager.reset()
    products = manager.tiled_render_products
    assert [product.cameras for product in products] == (
        [[f"/cameras/{lane}/{camera}"] for camera in range(2) for lane in range(3)]
        if per_camera else [[f"/cameras/{lane}/{camera}" for lane in range(3)] for camera in range(2)]
    )
    assert all(product.resolution == [4, 2] for product in products)

    wrist, head = manager.step(env_ids=[2, 0], cam_ids=[1, 0])
    assert list(wrist) == ["distance_to_image_plane", "rgba", "semantic_segmentation"]
    assert list(head) == ["rgb", "depth"]
    for camera, observed in ((1, wrist), (0, head)):
        for kind, entries in observed.items():
            for lane, entry in zip([2, 0], entries, strict=True):
                shape = (2, 4, 4 if kind in ("rgb", "rgba") else 1)
                dtype = {"rgb": np.uint8, "rgba": np.uint8, "semantic_segmentation": np.uint32}.get(
                    kind, np.float32
                )
                np.testing.assert_array_equal(entry["data"], np.full(shape, 10 * lane + camera, dtype=dtype))
                assert entry["data"].dtype == dtype
                assert entry["info"]["product"] == products[3 * camera + lane if per_camera else camera].path
    assert len(state.writes) == (10 if per_camera else 5)
    first_writes = list(state.writes)
    state.writes.clear()
    state.epoch = 4
    current = manager.step(env_ids=[2, 0], cam_ids=[1, 0])
    assert state.writes == first_writes
    assert current[0]["rgba"][0]["data"][0, 0, 0] == 25
    assert wrist["rgba"][0]["data"][0, 0, 0] == 21
    assert wrist["rgba"][0]["info"]["epoch"] == 0
    assert manager.step(env_ids=[], cam_ids=[0]) == [{"rgb": [], "depth": []}]


@pytest.mark.parametrize("per_camera", [False, True])
def test_capture_reuses_soft_reset_products_and_releases_replaced_cameras(camera_runtime, per_camera):
    manager, state = make_manager(camera_runtime, per_camera)
    manager.reset()
    original_products = manager.tiled_render_products
    state.events.clear()
    manager.reset()
    assert state.events == []
    assert manager.tiled_render_products == original_products

    manager.camera_manager.cameras = cameras()
    manager.reset()
    events = [event for event in state.events if event[0] in {"detach", "destroy"}]
    assert all(event[0] == "detach" for event in events[:-len(original_products)])
    assert events[-len(original_products):] == [("destroy", product.path) for product in original_products]
    assert set(manager.tiled_render_products).isdisjoint(original_products)

    state.events.clear()
    manager.destroy()
    assert not manager.tiled_render_products
    assert not manager._output_buffers
    assert manager.camera_manager.cameras
    assert sum(event[0] == "destroy" for event in state.events) == len(original_products)
    state.events.clear()
    manager.destroy()
    assert state.events == []


def test_capture_rolls_back_a_partial_annotator_setup_and_allows_retry(camera_runtime):
    manager, state = make_manager(camera_runtime, True)
    state.fail_attach = (2, "distance_to_image_plane")
    with pytest.raises(RuntimeError, match="annotator setup failed"):
        manager.reset()
    assert not manager.tiled_render_products
    assert not manager._output_buffers
    assert not manager.annotator_type
    assert sum(event[0] == "detach" for event in state.events) == 4
    assert sum(event[0] == "destroy" for event in state.events) == 2

    state.fail_attach = None
    manager.reset()
    assert len(manager.tiled_render_products) == 6
    assert [list(observation) for observation in manager.step()] == [
        ["rgb", "depth"], ["distance_to_image_plane", "rgba", "semantic_segmentation"]
    ]


def test_capture_attempts_every_product_release_if_an_annotator_cannot_detach(camera_runtime):
    manager, state = make_manager(camera_runtime, True)
    manager.reset()
    products = manager.tiled_render_products
    state.fail_detach = (products[0].path, "rgb")
    state.events.clear()

    with pytest.raises(ExceptionGroup, match="Could not release all camera products"):
        manager.destroy()
    assert len([event for event in state.events if event[0] == "detach"]) == 15
    assert state.events[-6:] == [("destroy", product.path) for product in products]
    assert not manager.tiled_render_products
    assert not manager._output_buffers
