from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("pxr")
from pxr import Sdf, Usd, UsdPhysics

from robodojo_runtime.parked_articulation_gravity import ParkedArticulationGravity
from robodojo_runtime.shared_world import SharedWorld


def make_object(stage, path):
    stage.DefinePrim(path, "Xform")
    body = stage.DefinePrim(path + "/body", "Xform")
    lid = stage.DefinePrim(path + "/lid", "Xform")
    for prim, original in ((body, False), (lid, True)):
        UsdPhysics.RigidBodyAPI.Apply(prim)
        prim.CreateAttribute("physxRigidBody:disableGravity", Sdf.ValueTypeNames.Bool).Set(original)
    obj = SimpleNamespace(stage=stage, usd_prim_path=path, initial_joint_positions=torch.tensor([0.3, -0.1]))
    obj.calls = []
    obj.set_linear_velocity = lambda value: obj.calls.append(("linear", value.clone()))
    obj.set_angular_velocity = lambda value: obj.calls.append(("angular", value.clone()))
    obj.set_joint_velocities = lambda value: obj.calls.append(("joint", value.clone()))
    return obj, body, lid


def test_park_restore_preserves_per_link_authorship_and_peer():
    stage = Usd.Stage.CreateInMemory()
    obj, body, lid = make_object(stage, "/World/selected")
    peer, peer_body, peer_lid = make_object(stage, "/World/peer")
    stage.SetEditTarget(stage.GetSessionLayer())
    body_attr = body.GetAttribute("physxRigidBody:disableGravity")
    lid_attr = lid.GetAttribute("physxRigidBody:disableGravity")
    body_attr.Set(False)  # Existing local authored value must survive unchanged.
    session = stage.GetSessionLayer()
    before_body = session.GetPropertyAtPath(body_attr.GetPath()).GetInfo("default")
    assert not session.GetPropertyAtPath(lid_attr.GetPath())  # Inherited source value.
    peer_before = (peer_body.GetAttribute(body_attr.GetName()).Get(), peer_lid.GetAttribute(lid_attr.GetName()).Get())
    helper = ParkedArticulationGravity()
    helper.park(obj)
    assert (body_attr.Get(), lid_attr.Get()) == (True, True)
    assert [name for name, _ in obj.calls] == ["linear", "angular", "joint"]
    assert all(torch.count_nonzero(value).item() == 0 for _, value in obj.calls)
    assert (peer_body.GetAttribute(body_attr.GetName()).Get(), peer_lid.GetAttribute(lid_attr.GetName()).Get()) == peer_before
    assert not peer.calls
    assert all(row["current"] for row in helper.audit(obj, active=False))

    # Restore the saved edit target even when the caller later changes it.
    stage.SetEditTarget(stage.GetRootLayer())
    helper.activate(obj)
    assert stage.GetEditTarget().GetLayer() == stage.GetRootLayer()
    assert (body_attr.Get(), lid_attr.Get()) == (False, True)
    assert session.GetPropertyAtPath(body_attr.GetPath()).GetInfo("default") == before_body
    assert not session.GetPropertyAtPath(lid_attr.GetPath())
    assert [row["current"] for row in helper.audit(obj, active=True)] == [False, True]


def test_missing_gravity_attribute_fails_before_mutating_any_link():
    stage = Usd.Stage.CreateInMemory()
    obj, body, lid = make_object(stage, "/World/selected")
    lid.RemoveProperty("physxRigidBody:disableGravity")
    helper = ParkedArticulationGravity()
    with pytest.raises(RuntimeError, match="Missing or time-varying"):
        helper.park(obj)
    assert body.GetAttribute("physxRigidBody:disableGravity").Get() is False
    assert not obj.calls


def test_stronger_opinion_fails_closed_and_rolls_back():
    stage = Usd.Stage.CreateInMemory()
    obj, body, lid = make_object(stage, "/World/selected")
    stage.SetEditTarget(stage.GetSessionLayer())
    body.GetAttribute("physxRigidBody:disableGravity").Set(False)
    stage.SetEditTarget(stage.GetRootLayer())
    helper = ParkedArticulationGravity()
    with pytest.raises(RuntimeError, match="Gravity override not composed"):
        helper.park(obj)
    assert (body.GetAttribute("physxRigidBody:disableGravity").Get(),
            lid.GetAttribute("physxRigidBody:disableGravity").Get()) == (False, True)
    assert not obj.calls


def test_repeated_park_and_activation_restores_changed_authored_value():
    stage = Usd.Stage.CreateInMemory()
    obj, body, lid = make_object(stage, "/World/selected")
    helper = ParkedArticulationGravity()
    helper.park(obj)
    with pytest.raises(RuntimeError, match="already parked"):
        helper.park(obj)
    helper.activate(obj)
    body.GetAttribute("physxRigidBody:disableGravity").Set(True)
    lid.GetAttribute("physxRigidBody:disableGravity").Set(False)
    helper.park(obj)
    helper.activate(obj)
    assert (body.GetAttribute("physxRigidBody:disableGravity").Get(),
            lid.GetAttribute("physxRigidBody:disableGravity").Get()) == (True, False)


def test_velocity_failure_restores_each_original_gravity_value():
    stage = Usd.Stage.CreateInMemory()
    obj, body, lid = make_object(stage, "/World/selected")
    def fail(_value):
        raise RuntimeError("native velocity write failed")
    obj.set_joint_velocities = fail
    helper = ParkedArticulationGravity()
    with pytest.raises(RuntimeError, match="native velocity write failed"):
        helper.park(obj)
    assert (body.GetAttribute("physxRigidBody:disableGravity").Get(),
            lid.GetAttribute("physxRigidBody:disableGravity").Get()) == (False, True)


@pytest.mark.parametrize("mode, flag", [("candidate", True), ("reset_dr_fast", "true")])
def test_opt_in_rejects_unsupported_reset_mode_or_non_boolean(mode, flag):
    config = {"task_name": "put_bottles_into_dustbin", "shared_world_reset_mode": mode,
              "shared_world_pause_parked_articulation_gravity": flag}
    with pytest.raises(ValueError, match="direct reset and a boolean"):
        SharedWorld(config, n_envs=2)
