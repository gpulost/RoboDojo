from copy import deepcopy
import importlib.util
from itertools import product
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import numpy as np
from omegaconf import DictConfig
import pytest
import torch

from robodojo_runtime import shared_world


def bottle_layout(models, offset):
    return {"Rigid": {"bottle": [
        {
            "category_idx": model,
            "label": f"bottle{idx}",
            "default_pos": [offset + idx, 0.1, 0.8],
            "default_ori": [1.0, 0.0, 0.0, 0.0] if offset == 0 else [0.0, 0.0, 0.0, 1.0],
            "scale": [1, 1, 1],
            "physics": {"type": "rigid", "mass": 0.15},
        }
        for idx, model in enumerate(models)
    ]}}


@pytest.fixture
def scene(monkeypatch, tmp_path):
    source = Path(__file__).parents[1] / "robodojo_runtime" / "_source"
    monkeypatch.syspath_prepend(str(source))
    prims = {}

    class Prim:
        def __init__(self, reference):
            self.reference = reference
            self.visible = True

        def IsValid(self):
            return True

        def GetStage(self):
            return stage

        def MakeInvisible(self):
            self.visible = False

        def MakeVisible(self):
            self.visible = True

    stage = SimpleNamespace(GetPrimAtPath=prims.get)

    def add_reference(usd_path, prim_path):
        assert prim_path not in prims
        prims[prim_path] = Prim(usd_path)
        return prims[prim_path]

    class SingleGeometryPrim:
        def __init__(self, **kwargs):
            pass

    class SingleRigidPrim:
        def __init__(self, prim_path, translation, orientation, **kwargs):
            self.prim_path = prim_path
            self._rigid_prim_view = SimpleNamespace(
                disable_gravities=lambda: setattr(self, "gravity", False),
                enable_gravities=lambda: setattr(self, "gravity", True),
            )
            self.gravity = True
            self.set_world_pose(np.add(translation, self.env_origin), orientation)

        def set_world_pose(self, position, orientation=None):
            self.position = np.array(position)
            if orientation is not None:
                self.orientation = np.array(orientation)

        def set_default_state(self, **kwargs):
            self.default_state = kwargs

        def set_linear_velocity(self, velocity):
            self.linear_velocity = velocity

        def set_angular_velocity(self, velocity):
            self.angular_velocity = velocity

        def initialize(self, **kwargs):
            self.initialized = True

        def set_mass(self, mass):
            pass

        def apply_physics_material(self, **kwargs):
            pass

    def mock_module(name, **attrs):
        module = ModuleType(name)
        module.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, module)

    mock_module("isaacsim.core.prims", SingleRigidPrim=SingleRigidPrim, SingleGeometryPrim=SingleGeometryPrim)
    mock_module("isaacsim.core.api.materials.physics_material", PhysicsMaterial=lambda **kwargs: object())
    mock_module("isaacsim.core.simulation_manager", SimulationManager=SimpleNamespace(get_physics_sim_view=object))
    mock_module("isaacsim.core.utils.prims", get_prim_at_path=prims.get, is_prim_path_valid=prims.__contains__, delete_prim=prims.pop)
    mock_module("isaacsim.core.utils.stage", add_reference_to_stage=add_reference, get_current_stage=lambda: stage)
    mock_module("isaacsim.core.utils.string", find_unique_string_name=lambda path, predicate: path)
    mock_module("omni")
    mock_module("omni.usd")
    mock_module("pxr", Gf=None, Sdf=None, Usd=None, UsdGeom=SimpleNamespace(Imageable=lambda prim: prim))
    mock_module("env.environment.isaac.isaac_rl_env", IsaacRLEnv=object)
    for name, cls in {
        "articulation": "ArticulationObject", "background": "Background", "dynamic": "DynamicObject",
        "fluid": "FluidObject", "garment": "GarmentObject", "geometry": "GeometryObject",
        "ground": "Ground", "light": "Light", "room": "Room", "table": "Table",
    }.items():
        mock_module(f"env.scene_manager.objects.{name}", **{cls: type(cls, (), {})})
    mock_module("env.scene_manager.objects.primitives", PRIMITIVE_MAP={})

    def load_source(name):
        spec = importlib.util.spec_from_file_location(name, source.joinpath(*name.split(".")).with_suffix(".py"))
        module = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, name, module)
        spec.loader.exec_module(module)
        return module

    layout = load_source("env.scene_manager.layout_manager")
    monkeypatch.setattr(layout, "OBJECTS_PATH", str(tmp_path))
    monkeypatch.setattr(layout, "load_object_metadata", lambda path, model: {
        "geometry": {"oriented_bbox": {"vertices": np.array(list(product([0, 1], repeat=3))) + model}}
    })
    load_source("env.scene_manager.objects.rigid")
    SceneManager = load_source("env.scene_manager.scene_manager").SceneManager
    manager = SceneManager(4, torch.device("cpu"), 5, DictConfig({}), DictConfig({}))
    manager.env_origins = torch.tensor([[0, 0, 0], [0, 5, 0], [5, 0, 0], [5, 5, 0]])
    manager.sim = SimpleNamespace(scene=SimpleNamespace(env_origins=manager.env_origins))
    return manager


def spawn_cold_bottles(scene, lane, layout):
    scene._tables[lane] = object()
    manager = scene.layout_manager
    manager.set_saved_layout(lane, layout)
    scene.config[f"env{lane}"] = manager.load_saved_layout(lane, reseed=False)
    scene.spawn_scene_objects(lane)
    for obj in scene.pending_initialization:
        obj.initialize()
    scene.pending_initialization.clear()


def test_pool_reuses_actual_paths_and_refreshes_saved_defaults(scene):
    layout0 = bottle_layout([41, 60, 25, 22], 0)
    layout3 = bottle_layout([5, 22, 50, 25], 1)
    spawn_cold_bottles(scene, 0, layout0)
    spawn_cold_bottles(scene, 3, layout0)
    manager = scene.layout_manager
    peer_records = manager.get_layout_records(0, "Rigid")
    original = {obj.model_id: obj for obj in scene._rigid_and_dynamic_objects[3].values()}

    env = SimpleNamespace(
        env_origins=scene.env_origins, scene_manager=scene,
        robot_manager=SimpleNamespace(robot_key=[]),
        camera_manager=SimpleNamespace(cameras_xform=[[] for _ in range(4)]),
    )
    for layout in (layout3, layout0):
        scene.reload_selected_rigid([3], [layout])
        bodies = shared_world._active_rigid_bodies(scene, 3)
        settled = {
            key: (np.array([0.01, 0.02, 0.03]), np.array([1.0, 0.0, 0.0, 0.0]), np.zeros(3), np.zeros(3))
            for key in bodies
        }
        shared_world._restore_state(env, 3, (settled, [], []))

        for record in manager.get_layout_records(3, "Rigid"):
            model = record["category_idx"]
            name = manager.get_instance_name(3, record["label"])
            obj = manager.get_scene_object(3, name)
            assert obj is bodies[record["label"], model]
            assert record["prim_path"] == obj.prim_path
            assert name == record["inst_name"] == obj.instance_name
            assert record["usd_path"] == scene.stage.GetPrimAtPath(obj.prim_path).reference
            assert obj.instance_config == DictConfig(record)
            authored = next(item for item in layout["Rigid"]["bottle"] if item["category_idx"] == model)
            assert list(obj.default_pos) == authored["default_pos"]
            assert list(obj.default_ori) == authored["default_ori"]
            np.testing.assert_allclose(obj.position - obj.env_origin, settled[record["label"], model][0])
            np.testing.assert_array_equal(manager.get_instance_bbox_vertices(name, 3)[0], [model] * 3)
            assert obj.gravity and scene.stage.GetPrimAtPath(obj.prim_path).visible
            if model in original:
                assert obj is original[model]
                np.testing.assert_allclose(obj.default_state["position"], np.add(obj.env_origin, authored["default_pos"]))
                np.testing.assert_array_equal(obj.default_state["orientation"], authored["default_ori"])

        active_models = {(obj.model_name, obj.model_id) for obj in bodies.values()}
        parked = set(scene._shared_rigid_pool[3]) - active_models
        for key in parked:
            obj = scene._shared_rigid_pool[3][key]
            assert obj.instance_name not in manager.instance_type_by_env[3]
            assert not obj.gravity and not scene.stage.GetPrimAtPath(obj.prim_path).visible
        assert manager.get_layout_records(0, "Rigid") is peer_records

    assert len(scene._shared_rigid_pool[3]) == 6


@pytest.mark.parametrize(("lane", "change", "message"), [
    (1, {"scale": [2, 2, 2]}, "requires unit scale"),
    (3, {"physics": {"type": "rigid", "mass": 0.25}}, "cannot change physics"),
    (3, {"visual": {"visible": False}}, "cannot change visual"),
    (3, {"physics": {"type": "geometry"}}, "requires catalog rigid topology"),
    (3, {"type": "cluttered"}, "requires catalog rigid topology"),
    (3, {"category_idx": False}, "requires catalog rigid topology"),
    (3, {"usd_path": "/some/other.usd"}, "requires the catalog USD reference"),
    (3, {"usd_path": 42}, "requires the catalog USD reference"),
])
def test_unsupported_rigid_change_preserves_all_layout_records(scene, lane, change, message):
    layout0 = bottle_layout([41, 60, 25, 22], 0)
    layout3 = bottle_layout([5, 22, 50, 25], 1)
    spawn_cold_bottles(scene, 0, layout0)
    spawn_cold_bottles(scene, 3, layout0)
    scene.reload_selected_rigid([3], [layout3])
    active = [objects.copy() for objects in scene._rigid_and_dynamic_objects]
    records = deepcopy(scene.layout_manager.get_layout_records(3, "Rigid"))
    mutated = deepcopy(layout0)
    mutated["Rigid"]["bottle"][0].update(change)

    with pytest.raises(ValueError, match=message):
        scene.reload_selected_rigid([0, lane], [layout3, mutated])

    assert scene._rigid_and_dynamic_objects == active
    assert scene.layout_manager.saved_layouts[0] is layout0
    assert scene.layout_manager.saved_layouts[3] is layout3
    assert scene.layout_manager.get_layout_records(3, "Rigid") == records
