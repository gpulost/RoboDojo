import importlib.util
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch


class RigidView:
    def __init__(self):
        self.count = 1
        self.pose = torch.zeros(1, 7)
        self.velocity = torch.zeros(1, 6)
        self.disabled = torch.zeros(1, dtype=torch.uint8)
        self.target = None

    def get_transforms(self):
        return self.pose

    def set_transforms(self, value, indices):
        self.pose[indices.long()] = value

    def set_kinematic_targets(self, value, indices):
        self.target = value.clone()

    def get_velocities(self):
        return self.velocity

    def set_velocities(self, value, indices):
        self.velocity[indices.long()] = value

    def get_disable_simulations(self):
        return self.disabled

    def set_disable_simulations(self, value, indices):
        self.disabled[indices.long()] = value
        if bool(value[0]):
            self.velocity.zero_()
            self.target = None


@pytest.fixture
def dynamic_module():
    pytest.importorskip("pxr.UsdPhysics")
    source = Path(__file__).resolve().parents[1] / "robodojo_runtime/_source/env/scene_manager/dynamic_bodies.py"
    spec = importlib.util.spec_from_file_location("dynamic_bodies", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_dynamic_child_bodies_restore_selected_composed_layout(dynamic_module):
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics

    module = dynamic_module
    asset = Usd.Stage.CreateInMemory()
    UsdGeom.Xform.Define(asset, "/Asset")
    branch = UsdGeom.Xform.Define(asset, "/Asset/Mount")
    branch.AddTranslateOp().Set((1, 0, 0))
    for name in ("Belt", "Cube", "Decoration"):
        prim = UsdGeom.Cube.Define(asset, f"/Asset/Mount/{name}").GetPrim()
        UsdGeom.Xformable(prim).AddTranslateOp().Set((0, 1, 0))
        api = UsdPhysics.RigidBodyAPI.Apply(prim)
        api.CreateRigidBodyEnabledAttr(name != "Decoration")
        api.CreateKinematicEnabledAttr(name == "Belt")
        if name == "Belt":
            prim.CreateAttribute("physxSurfaceVelocity:surfaceVelocity", Sdf.ValueTypeNames.Vector3f).Set((-.1, 0, 0))
        if name == "Cube":
            api.CreateVelocityAttr(Gf.Vec3f(1, 2, 3))
            api.CreateAngularVelocityAttr(Gf.Vec3f(0, 0, 90))

    stage = Usd.Stage.CreateInMemory()
    views, roots, bodies = {}, [], []
    for lane in range(2):
        root = UsdGeom.Xform.Define(stage, f"/Lane{lane}/Conveyor")
        root.GetPrim().GetReferences().AddReference(asset.GetRootLayer().identifier, "/Asset")
        root.AddTranslateOp().Set((10 * lane, 0, 0))
        root.AddRotateZOp().Set(90)
        root.AddScaleOp().Set((2, 2, 2))
        roots.append(root)
        actors = module.DynamicChildBody.capture(root.GetPrim())
        assert [body.path.rsplit("/", 1)[1] for body in actors] == ["Belt", "Cube"]
        bodies.append(actors)
        for body in actors:
            views[body.path] = RigidView()
            body.initialize(SimpleNamespace(create_rigid_body_view=views.__getitem__))
            body.reset(True, root.ComputeLocalToWorldTransform(Usd.TimeCode.Default()))
            body.verify(lane)

    peer = [body.read() for body in bodies[0]]
    belt, cube = bodies[1]
    assert cube.read()["pose_xyzw"][:3] == pytest.approx([8, 2, 0])
    assert cube.read()["velocity"] == pytest.approx([1, 2, 3, 0, 0, torch.pi / 2])
    surface = stage.GetPrimAtPath(belt.path).GetAttribute("physxSurfaceVelocity:surfaceVelocity")
    surface.Set((.01, 0., 0.))
    with pytest.raises(RuntimeError, match="surfaceVelocity diverged in lane 1"):
        belt.verify(1)
    views[belt.path].velocity.fill_(100)
    views[belt.path].target.fill_(100)
    views[cube.path].velocity.fill_(100)
    views[cube.path].pose.fill_(100)
    usd_offset = stage.GetPrimAtPath(cube.path).GetAttribute("xformOp:translate")
    usd_offset.Set((3, 4, 5))
    with pytest.raises(RuntimeError, match="pose_xyzw diverged in lane 1"):
        cube.verify(1)
    for active, offset in ((False, -1000), (True, 30)):
        for body in bodies[1]:
            body.enable_for_placement()
            assert not body.read()["simulation_disabled"]
        roots[1].GetPrim().GetAttribute("xformOp:translate").Set((offset, 0, 0))
        for body in bodies[1]:
            body.restore_usd()
            body.reset(active, roots[1].ComputeLocalToWorldTransform(Usd.TimeCode.Default()))
            body.verify(1)
            assert body.read()["pose_xyzw"][:3] == pytest.approx([offset - 2, 2, 0])
            assert body.read()["simulation_disabled"] == (not active)
        if active:
            assert torch.equal(views[belt.path].target, views[belt.path].pose)
        else:
            assert views[belt.path].target is None
        assert [body.read() for body in bodies[0]] == peer
    assert list(usd_offset.Get()) == [0, 1, 0]
    assert list(surface.Get()) == pytest.approx([-.1, 0, 0])
    assert belt.read()["kinematic"] and not cube.read()["kinematic"]


def test_graph_providers_register_actual_node_implementations(dynamic_module, monkeypatch):
    from pxr import Sdf, Usd

    stage = Usd.Stage.CreateInMemory()
    root = stage.DefinePrim("/Asset", "Xform")
    node = stage.DefinePrim("/Asset/Graph/Node", "OmniGraphNode")
    typ = node.CreateAttribute("node:type", Sdf.ValueTypeNames.Token)
    typ.Set("test.actual.provider.Node")
    registered, loaded = set(), []
    installed = ["test", "test.actual", "test.actual.provider"]

    def enable(provider, value):
        loaded.append(provider)
        registered.add(provider + ".Node")

    modules = {}
    for name in ("omni", "omni.graph", "omni.graph.core", "omni.kit", "omni.kit.app"):
        mod = modules[name] = ModuleType(name)
        monkeypatch.setitem(sys.modules, name, mod)
        parent, _, attr = name.rpartition(".")
        if parent:
            setattr(modules[parent], attr, mod)
    modules["omni.graph.core"].get_registered_nodes = lambda: list(registered)
    manager = SimpleNamespace(get_extensions=lambda: [{"name": p} for p in installed],
                              set_extension_enabled_immediate=enable)
    modules["omni.kit.app"].get_app = lambda: SimpleNamespace(get_extension_manager=lambda: manager)
    dynamic_module.ensure_graph_nodes(root)
    dynamic_module.ensure_graph_nodes(root)
    assert loaded == ["test.actual.provider"]
    typ.Set("test.actual.provider.DoesNotExist")
    with pytest.raises(RuntimeError, match="DoesNotExist.*unavailable"):
        dynamic_module.ensure_graph_nodes(root)
