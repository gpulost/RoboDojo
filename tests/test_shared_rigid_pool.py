from copy import deepcopy
import importlib.util
import random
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
            self.instanceable = False

        def SetInstanceable(self, value):
            self.instanceable = value
            return True

        def IsInstance(self):
            return self.instanceable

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
                disable_rigid_body_physics=lambda: setattr(self, "simulation", False),
                enable_rigid_body_physics=lambda: setattr(self, "simulation", True),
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
    mock_module("isaacsim.core.api.materials.preview_surface", PreviewSurface=object)
    mock_module("isaacsim.core.simulation_manager", SimulationManager=SimpleNamespace(get_physics_sim_view=object))
    mock_module("isaacsim.core.utils.prims", get_prim_at_path=prims.get, is_prim_path_valid=prims.__contains__, delete_prim=prims.pop)
    mock_module("isaacsim.core.utils.stage", add_reference_to_stage=add_reference, get_current_stage=lambda: stage)
    mock_module("isaacsim.core.utils.string", find_unique_string_name=lambda path, predicate: path)
    mock_module("isaacsim.core.utils", prims=sys.modules["isaacsim.core.utils.prims"])
    mock_module("isaacsim.core", utils=sys.modules["isaacsim.core.utils"])
    mock_module("isaacsim", core=sys.modules["isaacsim.core"])
    mock_module("omni")
    mock_module("omni.usd")
    mock_module("pxr", Gf=None, Sdf=None, Usd=None, UsdPhysics=None, UsdShade=None,
                UsdGeom=SimpleNamespace(Imageable=lambda prim: prim))
    mock_module("env.seeding", seed_everywhere=lambda *args, **kwargs: None)
    mock_module("utils.cluttered_generator", ClutteredGenerator=type(
        "ClutteredGenerator", (), {"reset": lambda self, *args, **kwargs: None}))
    mock_module("env.environment.isaac.isaac_rl_env", IsaacRLEnv=object)
    for name, cls in {
        "articulation": "ArticulationObject", "background": "Background", "dynamic": "DynamicObject",
        "fluid": "FluidObject", "garment": "GarmentObject",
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
    load_source("env.scene_manager.objects.geometry")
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


def test_cpu_cleanup_parks_each_retired_rigid_without_touching_peer(scene):
    spawn_cold_bottles(scene, 0, bottle_layout([1, 2], 0))
    spawn_cold_bottles(scene, 1, bottle_layout([3], 0))
    retiring = list(scene._rigid_and_dynamic_objects[0].values())
    peer, = scene._rigid_and_dynamic_objects[1].values()
    original_peer_position = peer.position.copy()
    destroyed = []
    for obj in retiring:
        def destroy(obj=obj):
            assert obj.position[2] >= 1000
            assert obj.gravity is False
            assert obj._rigid_prim_view is not None
            assert obj.simulation is False
            destroyed.append(obj.prim_path)
        obj.destroy = destroy

    scene.clear_scene_objects(0)

    assert len(destroyed) == 2
    assert not scene._rigid_and_dynamic_objects[0]
    np.testing.assert_array_equal(peer.position, original_peer_position)
    assert peer.gravity and scene._rigid_and_dynamic_objects[1]


def test_cpu_cleanup_attempts_destroy_after_rigid_parking_failure(scene):
    spawn_cold_bottles(scene, 0, bottle_layout([1], 0))
    retired, = scene._rigid_and_dynamic_objects[0].values()
    events = []
    def park():
        events.append('park')
        raise ValueError('parking failed')
    retired.park_for_reset = park
    retired.destroy = lambda: events.append('destroy')

    with pytest.raises(ValueError, match='parking failed'):
        scene.clear_scene_objects(0)

    assert events == ['park', 'destroy']
    assert list(scene._rigid_and_dynamic_objects[0].values()) == [retired]


def test_cpu_cleanup_relocates_retired_geometry_without_consuming_rng(scene):
    from env.scene_manager.objects.geometry import GeometryObject

    events = []
    retired = object.__new__(GeometryObject)
    retired.prim_path = '/World/envs/env_0/old_slot'
    retired.default_ori = [1, 0, 0, 0]
    retired.scale = [1, 2, 3]
    retired.set_local_pose = lambda **kwargs: events.append(('relocate', kwargs))
    retired.set_local_scale = lambda scale: events.append(('scale', scale))
    retired.destroy = lambda: events.append(('destroy', None))
    peer = object.__new__(GeometryObject)
    scene._geometry_objects[0]['old_slot'] = retired
    scene._geometry_objects[1]['peer_slot'] = peer
    before = random.getstate()

    scene.clear_scene_objects(0)

    assert random.getstate() == before
    assert [x[0] for x in events] == ['relocate', 'scale', 'destroy']
    rng = random.Random(retired.prim_path)
    assert events[0][1]['translation'] == tuple(100000.0 + rng.uniform(-1000, 1000) for _ in range(3))
    assert not scene._geometry_objects[0]
    assert scene._geometry_objects[1]['peer_slot'] is peer


def test_geometry_relocation_without_rng_preserves_legacy_global_draws(scene):
    from env.scene_manager.objects.geometry import GeometryObject

    retired = object.__new__(GeometryObject)
    retired.default_ori = [1, 0, 0, 0]
    retired.scale = [1, 1, 1]
    positions = []
    retired.set_local_pose = lambda **kwargs: positions.append(kwargs['translation'])
    retired.set_local_scale = lambda scale: None
    expected = random.Random()
    expected.setstate(random.getstate())
    translation = tuple(100000.0 + expected.uniform(-1000, 1000) for _ in range(3))

    retired.relocate_offscreen()

    assert positions == [translation]
    assert random.getstate() == expected.getstate()


def test_cpu_geometry_cleanup_keeps_concurrent_global_rng_draw(scene):
    from env.scene_manager.objects.geometry import GeometryObject

    retired = object.__new__(GeometryObject)
    retired.prim_path = '/World/envs/env_0/old_slot'
    seen = []
    def relocate(*, rng):
        seen.append(random.random())  # A draw interleaved from another caller.
        seen.append(rng.uniform(-1000, 1000))
    retired.relocate_offscreen = relocate
    retired.destroy = lambda: None
    scene._geometry_objects[0]['old_slot'] = retired
    expected = random.Random()
    expected.setstate(random.getstate())
    first = expected.random()
    next_draw = expected.random()

    scene.clear_scene_objects(0)

    assert seen[0] == first
    assert random.random() == next_draw


def test_cpu_geometry_cleanup_attempts_destroy_after_relocation_failure(scene):
    from env.scene_manager.objects.geometry import GeometryObject

    retired = object.__new__(GeometryObject)
    retired.prim_path = '/World/envs/env_0/old_slot'
    events = []
    def relocate(*, rng):
        events.append('relocate')
        raise ValueError('relocation failed')
    retired.relocate_offscreen = relocate
    retired.destroy = lambda: events.append('destroy')
    scene._geometry_objects[0]['old_slot'] = retired

    with pytest.raises(ValueError, match='relocation failed'):
        scene.clear_scene_objects(0)

    assert events == ['relocate', 'destroy']
    assert scene._geometry_objects[0]['old_slot'] is retired


def test_cpu_geometry_cleanup_preserves_both_failures(scene):
    from env.scene_manager.objects.geometry import GeometryObject

    retired = object.__new__(GeometryObject)
    retired.prim_path = '/World/envs/env_0/old_slot'
    def relocate(*, rng):
        raise ValueError('relocation failed')
    def destroy():
        raise RuntimeError('destroy failed')
    retired.relocate_offscreen = relocate
    retired.destroy = destroy

    with pytest.raises(ValueError, match='relocation failed') as caught:
        scene.delete_scene_object(retired)

    assert isinstance(caught.value.__cause__, RuntimeError)
    assert str(caught.value.__cause__) == 'destroy failed'


def test_cuda_geometry_cleanup_deletes_prim_without_relocating(scene, monkeypatch):
    from env.scene_manager.objects.geometry import GeometryObject
    scene_module = sys.modules['env.scene_manager.scene_manager']

    retired = object.__new__(GeometryObject)
    retired.prim_path = '/World/envs/env_0/old_slot'
    retired.relocate_offscreen = lambda **kwargs: pytest.fail('unexpected relocation')
    retired.destroy = lambda: pytest.fail('unexpected destroy')
    deleted = []
    monkeypatch.setattr(scene_module, 'is_prim_path_valid', lambda path: True)
    monkeypatch.setattr(scene_module, 'delete_prim', deleted.append)
    scene.device = torch.device('cuda')
    scene._geometry_objects[0]['old_slot'] = retired

    scene.clear_scene_objects(0)

    assert deleted == [retired.prim_path]
    assert not scene._geometry_objects[0]


def test_native_instance_preserves_per_lane_body_and_material(scene, tmp_path):
    path = tmp_path / "Rigid" / "bottle" / "00002" / "object.usdz"
    path.parent.mkdir(parents=True)
    path.touch()
    scene._shared_pooled_geometry = "native_instance"
    layout = bottle_layout([2], 0)
    spawn_cold_bottles(scene, 0, layout)
    obj, = scene._rigid_and_dynamic_objects[0].values()
    prim = obj.stage.GetPrimAtPath(obj.prim_path)
    assert prim.IsInstance()
    assert obj.physics_material_path == "/World/SharedPoolMaterials" + obj.prim_path + "/physics_material"
    assert obj.usd_path == str(path)


def test_pickup_pool_separates_rigid_and_clutter_with_same_model(scene, tmp_path):
    for kind in ("Rigid", "Clutter"):
        path = tmp_path / kind / "toy" / "00002" / "object.usdz"
        path.parent.mkdir(parents=True)
        path.touch()
    record = {"category_idx": 2, "default_pos": [0., 0., 1.],
              "default_ori": [1., 0., 0., 0.], "scale": [1, 1, 1],
              "physics": {"type": "rigid", "mass": 0.15}}
    pooled = {"Rigid": {"toy": [{**record, "label": "pool0"},
                                {**record, "type": "cluttered", "label": "pool1"}]}}
    scene._shared_include_clutter = True
    scene._shared_pool_size = 2
    scene.num_envs = 1
    spawn_cold_bottles(scene, 0, pooled)
    scene.initialize_shared_pool()
    scene._shared_preallocate = True
    assert set(scene._shared_rigid_pool[0]) == {("Rigid", "toy", 2), ("Clutter", "toy", 2)}
    for kind in ("Rigid", "Clutter", "Rigid"):
        item = {**record, "label": "target"}
        if kind == "Clutter":
            item["type"] = "cluttered"
        scene.reload_selected_rigid([0], [{"Rigid": {"toy": [item]}}])
        obj = next(iter(scene._rigid_and_dynamic_objects[0].values()))
        assert obj is scene._shared_rigid_pool[0][kind, "toy", 2]
        assert f"/{kind}/toy/00002/" in obj.usd_path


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


def test_missing_preallocated_model_rejects_before_mutation(scene, monkeypatch):
    original = bottle_layout([41, 60, 25, 22], 0)
    requested = bottle_layout([5, 22, 50, 25], 1)
    spawn_cold_bottles(scene, 3, original)
    scene._shared_preallocate = True
    records = list(scene.layout_manager.get_layout_records(3, "Rigid"))
    objects = dict(scene._rigid_and_dynamic_objects[3])
    def unexpected_spawn(*args, **kwargs):
        raise AssertionError("live spawn attempted")
    monkeypatch.setattr(scene, "spawn_category_objects", unexpected_spawn)
    with pytest.raises(RuntimeError, match="Missing preallocated shared rigid"):
        scene.reload_selected_rigid([3], [requested])
    assert scene.layout_manager.get_layout_records(3, "Rigid") == records
    assert scene._rigid_and_dynamic_objects[3] == objects


def test_initialize_fixed_pool_disables_every_body(scene):
    events = []
    for lane in range(4):
        rows = [{"inst_name": str(model), "label": f"pool{model}"} for model in range(10)]
        scene.layout_manager.saved_layouts[lane] = {"Rigid": {"bottle": list(rows)}}
        scene.config[f"env{lane}"] = {"Rigid": {"bottle": list(rows)}}
        geometry = scene.layout_manager.object_records_by_type["Geometry"]
        geometry.add_instance(lane, {"inst_name": "bin"}, {"fixture": True})
        scene.layout_manager.instance_type_by_env[lane]["bin"] = "geometry"
        for model in range(10):
            obj = SimpleNamespace(
                model_name="bottle", model_id=model,
                initialize=lambda lane=lane, model=model: events.append(("initialize", lane, model)),
                park_for_reset=lambda lane=lane, model=model: events.append(("park", lane, model)),
            )
            name = str(model)
            scene._rigid_and_dynamic_objects[lane][name] = obj
            records = scene.layout_manager.object_records_by_type["Rigid"]
            records.add_instance(lane, {"inst_name": name, "label": f"pool{model}"}, {})
            scene.layout_manager.instance_type_by_env[lane][name] = "rigid"
            scene.pending_initialization.append(obj)
    scene.initialize_shared_pool()
    assert len(events) == 80
    assert sum(event[0] == "initialize" for event in events) == 40
    assert sum(event[0] == "park" for event in events) == 40
    assert not scene.pending_initialization
    assert all(len(pool) == 10 for pool in scene._shared_rigid_pool)
    assert all(not objects for objects in scene._rigid_and_dynamic_objects)
    assert all(not scene.layout_manager.get_layout_records(lane, "Rigid") for lane in range(4))
    assert all(scene.layout_manager.instance_type_by_env[lane] == {"bin": "geometry"} for lane in range(4))
    assert all(scene.layout_manager.get_layout_records(lane, "Geometry") == [{"inst_name": "bin"}]
               for lane in range(4))
    assert all(scene.layout_manager.object_records_by_type["Geometry"].metadata_by_env[lane]["bin"] == {"fixture": True}
               for lane in range(4))
    assert all(not scene.layout_manager.saved_layouts[lane]["Rigid"]["bottle"] for lane in range(4))
    assert all(not scene.config[f"env{lane}"]["Rigid"]["bottle"] for lane in range(4))


@pytest.fixture
def real_usd_modules():
    pytest.importorskip("pxr")
    from pxr import Usd, UsdGeom, UsdPhysics
    return Usd, UsdGeom, UsdPhysics


@pytest.mark.parametrize("global_shape", [False, True])
def test_preplay_groups_cover_lane_shapes_and_reject_global_colliders(real_usd_modules, scene, monkeypatch, global_shape):
    Usd, UsdGeom, UsdPhysics = real_usd_modules
    stage = Usd.Stage.CreateInMemory()
    UsdPhysics.Scene.Define(stage, "/World/PhysicsScene")
    if global_shape:
        UsdPhysics.CollisionAPI.Apply(UsdGeom.Cube.Define(stage, "/World/extra").GetPrim())
    expected = []
    for lane in range(4):
        root = UsdGeom.Xform.Define(stage, scene.env_roots[lane]).GetPrim()
        cube = UsdGeom.Cube.Define(stage, f"{root.GetPath()}/table")
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
        expected.append(cube.GetPath())
        scene._tables[lane] = SimpleNamespace(apply_saved_pose=lambda: None)
    scene.stage = stage
    for name in ("spawn_scene_objects", "reload_ground", "reload_room", "reload_table"):
        monkeypatch.setattr(scene, name, lambda *args, **kwargs: None)
    applied = []
    class FakeAttr:
        def Set(self, value):
            applied.append(value)
    class FakeSceneAPI:
        @staticmethod
        def Apply(prim):
            return SimpleNamespace(CreateInvertCollisionGroupFilterAttr=lambda: FakeAttr())
    pxr = sys.modules["pxr"]
    monkeypatch.setattr(pxr, "Usd", Usd, raising=False)
    monkeypatch.setattr(pxr, "UsdGeom", UsdGeom, raising=False)
    monkeypatch.setattr(pxr, "UsdPhysics", UsdPhysics, raising=False)
    monkeypatch.setattr(pxr, "PhysxSchema", SimpleNamespace(PhysxSceneAPI=FakeSceneAPI), raising=False)
    if global_shape:
        with pytest.raises(RuntimeError, match="unowned global colliders"):
            scene.preallocate_before_play()
        return
    scene.preallocate_before_play()
    assert applied == [False]
    groups = [UsdPhysics.CollisionGroup.Get(stage, f"/World/collisions/group{i}") for i in range(4)]
    table = UsdPhysics.CollisionGroup.ComputeCollisionGroupTable(stage)
    for lane, group in enumerate(groups):
        member = group.GetCollidersCollectionAPI().ComputeMembershipQuery()
        assert set(Usd.CollectionAPI.ComputeIncludedPaths(member, stage)) == {expected[lane]}
        for other_lane, other in enumerate(groups):
            assert table.IsCollisionEnabled(group.GetPath(), other.GetPath()) == (lane == other_lane)


def test_direct_pool_resets_repeated_instances_without_stepping_or_mutating_peer(scene, monkeypatch):
    from env.scene_manager.shared_layout import SharedLayoutBindings
    from robodojo_runtime.layout_pool import SavedLayoutPool

    first = bottle_layout([2, 2], 0)
    second = bottle_layout([2, 5], 2)
    second["Rigid"]["bottle"][0]["physics"]["mass"] = 0.4
    catalog = SavedLayoutPool([first, second])
    scene.shared_layouts = SharedLayoutBindings(scene, catalog)
    scene.update_env_seeds([1, 2, 3, 4])
    for lane in range(scene.num_envs):
        manager = scene.layout_manager
        manager.set_saved_layout(lane, catalog.cold_layout(first))
        scene.config[f"env{lane}"] = manager.load_saved_layout(lane)
        scene.spawn_scene_objects(lane)
    scene.shared_layouts.initialize()
    # The stub PhysX backend keeps world positions and velocities on each wrapper.
    def apply(obj):
        obj.set_world_pose(np.add(obj.env_origin, obj.default_pos), obj.default_ori)
        obj._apply_default_velocities()
    for pool in scene._shared_rigid_pool:
        for obj in pool.values():
            monkeypatch.setattr(obj, "apply_saved_pose", lambda obj=obj: apply(obj))
    scene.shared_layouts.reload([0, 3], [first, first])
    peer = {name: (obj, obj.position.copy()) for name, obj in scene._rigid_and_dynamic_objects[0].items()}
    first_names = tuple(scene._rigid_and_dynamic_objects[3])
    assert len(set(first_names)) == 2
    assert scene._rigid_and_dynamic_objects[1] == {}
    np_state, py_state = np.random.get_state(), random.getstate()
    scene.shared_layouts.reload([3], [second])
    assert random.getstate() == py_state
    np.testing.assert_array_equal(np.random.get_state()[1], np_state[1])
    assert np.random.get_state()[2:] == np_state[2:]
    assert list(scene._rigid_and_dynamic_objects[0]) == list(peer)
    for name, (obj, position) in peer.items():
        assert scene._rigid_and_dynamic_objects[0][name] is obj
        np.testing.assert_array_equal(obj.position, position)
    assert not set(first_names).intersection(scene._rigid_and_dynamic_objects[3])
    for obj in scene._rigid_and_dynamic_objects[3].values():
        assert obj.simulation
        np.testing.assert_allclose(obj.position, np.add(scene.env_origins[3], obj.default_pos))
    scene.shared_layouts.reload([3], [first])
    assert tuple(scene._rigid_and_dynamic_objects[3]) == first_names


def test_native_placement_skips_only_requested_lanes_and_settle(scene):
    from env.scene_manager.objects.articulation import ArticulationObject
    from env.scene_manager.objects.fluid import FluidObject

    calls = []
    for lane in (0, 2):
        scene._tables[lane] = SimpleNamespace(apply_saved_pose=lambda lane=lane: calls.append((lane, "table")))
        articulation = ArticulationObject()
        articulation.apply_saved_pose = lambda *, update_app, lane=lane: calls.append((lane, "joint", update_app))
        scene._articulation_objects[lane]["joint"] = articulation
        fluid = FluidObject()
        fluid.apply_saved_pose = lambda *, restore_authored, lane=lane: calls.append((lane, "fluid", restore_authored))
        scene._fluid_objects[lane]["particles"] = fluid
        scene._garment_objects[lane]["shirt"] = SimpleNamespace(
            apply_saved_pose=lambda lane=lane: calls.append((lane, "garment")))
    scene.sim.sim_step = lambda **kw: pytest.fail("A selective reset stepped physics")
    scene.apply_saved_poses([2], settle=False)
    assert calls == [(2, "table"), (2, "joint", False), (2, "garment"), (2, "fluid", True)]


def test_geometry_rebind_writes_unit_quaternion_and_checks_readback(scene):
    from env.scene_manager.shared_layout import SharedLayoutBindings
    from robodojo_runtime.layout_pool import SavedLayoutPool, iter_slots

    record = {
        "category_idx": 0, "label": "stand", "default_pos": [0., -0.47, 0.765],
        "default_ori": [0.707, -0.707, 0., 0.], "scale": [1., 1., 1.],
        "physics": {"type": "geometry"}, "visual": {"visible": False},
    }
    layout = {"Geometry": {"stand": [record]}}
    bindings = SharedLayoutBindings(scene, SavedLayoutPool([layout]))
    slot, _ = next(iter_slots(layout))
    stand = SimpleNamespace()
    bindings.objects[0][slot] = (("/stand0", "stand0"), stand, 0)
    scene.update_env_seeds([4, 3, 2, 1])
    scene.layout_manager.load_saved_layout = lambda *args, **kwargs: deepcopy(layout)
    scene.apply_saved_poses = lambda lanes, settle: setattr(stand, "pose", (stand.default_pos, stand.default_ori))
    stand.get_local_pose = lambda: stand.pose

    bindings.reload([0], [layout])
    np.testing.assert_allclose(stand.pose[1], [2**-.5, -2**-.5, 0., 0.], atol=1e-7)
    assert record["default_ori"] == [0.707, -0.707, 0., 0.]
    bindings.verify_saved_poses([0])
    # The backend reconstructed the remaining component from the rounded scalar.
    stand.pose = (stand.pose[0], [-0.707, np.sqrt(1. - 0.707**2), 0., 0.])
    with pytest.raises(RuntimeError, match=r"Geometry orientation diverged.*stand0.*actual.*expected"):
        bindings.verify_saved_poses([0])


@pytest.mark.parametrize("kind", ["Garment", "Fluid"])
def test_rigid_cpu_dynamics_rejects_gpu_only_pool_entries(kind):
    from robodojo_runtime.layout_pool import SavedLayoutPool
    record = {"category_idx": 0, "physics": {"type": kind.lower()}}
    catalog = SavedLayoutPool([{}, {kind: {"item": [record]}}])
    with pytest.raises(ValueError, match=kind):
        catalog.require_rigid_dynamics()
    SavedLayoutPool([{}]).require_rigid_dynamics()
