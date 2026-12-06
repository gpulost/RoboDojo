from types import SimpleNamespace

import torch

from robodojo_runtime.articulation_drives import read_drives, restore_drives


def test_restore_nonzero_articulation_commands_without_touching_the_peer():
    def lane(offset):
        view = SimpleNamespace()
        data = {}
        for i, field in enumerate(("position_targets", "velocity_targets", "actuation_forces")):
            value = torch.tensor([[i + 0.25, i - 0.5]]) + offset
            data[field] = value
            setattr(view, f"get_dof_{field}", lambda value=value: value)
            def write(target, indices, value=value):
                assert indices.tolist() == [0]
                value[indices.long()] = target
            setattr(view, f"set_dof_{field}", write)
        return view, data

    selected, commands = lane(0.)
    peer, peer_commands = lane(10.)
    initial = read_drives(selected)
    for value in commands.values():
        value.add_(4.)
    for value in peer_commands.values():
        value.sub_(2.)
    running_peer = read_drives(peer)
    restore_drives(selected, initial)
    for field in initial:
        torch.testing.assert_close(commands[field], initial[field])
        torch.testing.assert_close(peer_commands[field], running_peer[field])
    torch.testing.assert_close(commands["actuation_forces"], torch.tensor([[2.25, 1.5]]))


def test_disable_sleep_only_authors_articulation_roots(monkeypatch):
    import sys
    from types import SimpleNamespace
    import pytest
    pxr = pytest.importorskip("pxr")
    from pxr import Sdf, Usd, UsdPhysics
    from robodojo_runtime.articulation_drives import disable_articulation_sleep

    stage = Usd.Stage.CreateInMemory()
    rigid = stage.DefinePrim("/World/rigid", "Xform")
    UsdPhysics.RigidBodyAPI.Apply(rigid)
    class FakePhysxArticulation:
        @staticmethod
        def Apply(prim):
            return SimpleNamespace(CreateSleepThresholdAttr=lambda: prim.CreateAttribute(
                "physxArticulation:sleepThreshold", Sdf.ValueTypeNames.Float))
    module = SimpleNamespace(PhysxArticulationAPI=FakePhysxArticulation)
    monkeypatch.setattr(pxr, "PhysxSchema", module, raising=False)
    monkeypatch.setitem(sys.modules, "pxr.PhysxSchema", module)
    with pytest.raises(RuntimeError, match="no native articulation roots"):
        disable_articulation_sleep(stage)
    for name in ["arm", "object"]:
        root = stage.DefinePrim("/World/" + name, "Xform")
        UsdPhysics.ArticulationRootAPI.Apply(root)
        root.CreateAttribute("physxArticulation:sleepThreshold", Sdf.ValueTypeNames.Float).Set(0.25)
    result = disable_articulation_sleep(stage)
    assert len(result) == 2
    assert all(old == 0.25 and attr.Get() == 0.0 for attr, old in result.items())
    assert not rigid.GetAttribute("physxArticulation:sleepThreshold")
