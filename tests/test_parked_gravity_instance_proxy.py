"""Real USD traversal must reject nested rigid-body instance proxies before writes."""
from types import SimpleNamespace

import pytest
from pxr import Sdf, Usd, UsdGeom, UsdPhysics

from robodojo_runtime import parked_articulation_gravity as gravity


def instance_scene(with_attribute):
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.Xform.Define(stage, '/Asset')
    source = UsdGeom.Xform.Define(stage, '/Asset/Rigid').GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(source)
    if with_attribute:
        source.CreateAttribute('physxRigidBody:disableGravity', Sdf.ValueTypeNames.Bool).Set(False)
    root = UsdGeom.Xform.Define(stage, '/World/actor').GetPrim()
    regular = UsdGeom.Xform.Define(stage, '/World/actor/regular').GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(regular)
    regular.CreateAttribute('physxRigidBody:disableGravity', Sdf.ValueTypeNames.Bool).Set(False)
    instance = UsdGeom.Xform.Define(stage, '/World/actor/instance').GetPrim()
    instance.GetReferences().AddInternalReference('/Asset')
    instance.SetInstanceable(True)
    proxy = stage.GetPrimAtPath('/World/actor/instance/Rigid')
    assert instance.IsInstance() and proxy.IsInstanceProxy() and proxy.HasAPI(UsdPhysics.RigidBodyAPI)
    assert proxy not in list(Usd.PrimRange(root))
    assert proxy in list(Usd.PrimRange(root, Usd.TraverseInstanceProxies()))
    return stage, regular, proxy


@pytest.mark.parametrize('with_attribute', [False, True])
def test_schema_preparation_rejects_nested_rigid_proxy_even_with_bool(monkeypatch, with_attribute):
    import pxr
    # A real PhysxSchema package is not part of usd-core; neither Apply nor
    # HasAPI should be reached because existing regular attributes are valid.
    monkeypatch.setattr(pxr, 'PhysxSchema', SimpleNamespace(PhysxRigidBodyAPI=object()), raising=False)
    stage, regular, proxy = instance_scene(with_attribute)
    obj = SimpleNamespace(stage=stage, usd_prim_path='/World/actor')
    scene = SimpleNamespace(stage=stage, _articulation_objects=[{'actor': obj}])
    with pytest.raises(RuntimeError, match='instance proxy'):
        gravity.prepare_gravity_schema_before_play(scene, 0)
    assert regular.GetAttribute('physxRigidBody:disableGravity').Get() is False
    attr = proxy.GetAttribute('physxRigidBody:disableGravity')
    if with_attribute:
        assert attr and attr.Get() is False
    else:
        assert not attr


@pytest.mark.parametrize('with_attribute', [False, True])
def test_parking_rejects_nested_rigid_proxy_before_mutating_any_link(with_attribute):
    stage, regular, proxy = instance_scene(with_attribute)
    calls = []
    obj = SimpleNamespace(stage=stage, usd_prim_path='/World/actor', initial_joint_positions=[0.],
                          set_linear_velocity=lambda value: calls.append('linear'),
                          set_angular_velocity=lambda value: calls.append('angular'),
                          set_joint_velocities=lambda value: calls.append('joint'))
    with pytest.raises(RuntimeError, match='instance proxy'):
        gravity.ParkedArticulationGravity().park(obj)
    assert regular.GetAttribute('physxRigidBody:disableGravity').Get() is False
    assert calls == []
