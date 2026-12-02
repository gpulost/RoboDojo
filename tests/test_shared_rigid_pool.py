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


def test_jit_rebind_respects_capacity_and_keeps_peer(scene, monkeypatch):
    first = bottle_layout([1, 2, 3, 4], 0)
    second = bottle_layout([4, 5, 6, 7], 1)
    spawn_cold_bottles(scene, 0, first)
    spawn_cold_bottles(scene, 1, first)
    peer_objects = dict(scene._rigid_and_dynamic_objects[1])
    peer_records = deepcopy(scene.layout_manager.get_layout_records(1, 'Rigid'))
    events = []
    for obj in scene._rigid_and_dynamic_objects[0].values():
        monkeypatch.setattr(obj, 'park_for_reset', lambda obj=obj: events.append(('park',0,obj.model_id)))
    monkeypatch.setattr(scene, '_jit_remove_parked_actor', lambda lane, obj: events.append(('remove',lane,obj.model_id)))
    monkeypatch.setattr(scene, '_jit_rebind_views', lambda: events.append(('rebind',)), raising=False)
    monkeypatch.setattr(scene, '_jit_add_actor', lambda lane, obj: events.append(('add',lane,obj.model_id)))
    scene._shared_jit_capacity = 4
    scene._shared_preallocate = True
    scene.reload_selected_rigid([0], [second])
    assert set(scene._shared_rigid_pool[0]) == {('bottle', 4), ('bottle', 5), ('bottle', 6), ('bottle', 7)}
    assert sorted(x[2] for x in events if x[0] == 'remove') == [1, 2, 3]
    assert sorted(x[2] for x in events if x[0] == 'add') == [5, 6, 7]
    assert [x[0] for x in events[:7]] == ['park'] * 3 + ['remove'] * 3 + ['rebind']
    assert scene._rigid_and_dynamic_objects[1] == peer_objects
    assert scene.layout_manager.get_layout_records(1, 'Rigid') == peer_records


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


def test_jit_collision_collection_add_remove_on_real_usd(real_usd_modules, scene, monkeypatch):
    Usd, UsdGeom, UsdPhysics = real_usd_modules
    stage = Usd.Stage.CreateInMemory()
    scene.stage = stage
    scene.num_envs = 2
    groups = []
    for lane in range(2):
        group = UsdPhysics.CollisionGroup.Define(stage, f'/World/collisions/group{lane}')
        collection = group.GetCollidersCollectionAPI()
        collection.CreateExpansionRuleAttr().Set('explicitOnly')
        fixture = UsdGeom.Cube.Define(stage, f'/World/envs/env_{lane}/fixture')
        UsdPhysics.CollisionAPI.Apply(fixture.GetPrim())
        collection.CreateIncludesRel().SetTargets([fixture.GetPath()])
        groups.append(group)
    groups[0].CreateFilteredGroupsRel().SetTargets([groups[1].GetPath()])
    groups[1].CreateFilteredGroupsRel().SetTargets([groups[0].GetPath()])
    actor = UsdGeom.Xform.Define(stage, '/World/envs/env_0/rigid/new')
    shape = UsdGeom.Cube.Define(stage, '/World/envs/env_0/rigid/new/collision')
    UsdPhysics.CollisionAPI.Apply(shape.GetPrim())
    pxr = sys.modules['pxr']
    monkeypatch.setattr(pxr, 'Usd', Usd, raising=False)
    monkeypatch.setattr(pxr, 'UsdPhysics', UsdPhysics, raising=False)
    obj = SimpleNamespace(prim_path=str(actor.GetPath()), park_for_reset=lambda: None)
    scene._jit_add_actor(0, obj)
    a = groups[0].GetCollidersCollectionAPI()
    b = groups[1].GetCollidersCollectionAPI()
    assert {str(p) for p in a.GetIncludesRel().GetTargets()} == {'/World/envs/env_0/fixture', str(shape.GetPath())}
    assert {str(p) for p in b.GetIncludesRel().GetTargets()} == {'/World/envs/env_1/fixture'}
    pairs = UsdPhysics.FilteredPairsAPI(actor.GetPrim()).GetFilteredPairsRel()
    assert {str(p) for p in pairs.GetTargets()} == {'/World/envs/env_1/fixture'}
    scene._shared_rigid_pool[0]['actor'] = obj
    peer = UsdGeom.Xform.Define(stage, '/World/envs/env_1/rigid/new')
    peer_shape = UsdGeom.Cube.Define(stage, '/World/envs/env_1/rigid/new/collision')
    UsdPhysics.CollisionAPI.Apply(peer_shape.GetPrim())
    peer_obj = SimpleNamespace(prim_path=str(peer.GetPath()), park_for_reset=lambda: None)
    scene._jit_add_actor(1, peer_obj)
    scene._shared_rigid_pool[1]['peer'] = peer_obj
    peer_pairs = UsdPhysics.FilteredPairsAPI(peer.GetPrim()).GetFilteredPairsRel()
    assert {str(p) for p in peer_pairs.GetTargets()} == {'/World/envs/env_0/fixture', str(shape.GetPath())}
    scene._jit_prune_inbound_filtered_pairs(0, obj)
    assert {str(p) for p in peer_pairs.GetTargets()} == {'/World/envs/env_0/fixture'}
    table = UsdPhysics.CollisionGroup.ComputeCollisionGroupTable(stage)
    assert not table.IsCollisionEnabled(groups[0].GetPath(), groups[1].GetPath())
    scene._jit_change_collision_group(0, obj, add=False)
    assert {str(p) for p in a.GetIncludesRel().GetTargets()} == {'/World/envs/env_0/fixture'}
    assert {str(p) for p in b.GetIncludesRel().GetTargets()} == {'/World/envs/env_1/fixture', str(peer_shape.GetPath())}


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
