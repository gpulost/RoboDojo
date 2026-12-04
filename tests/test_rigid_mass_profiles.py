import json
from types import SimpleNamespace

import numpy as np
import pytest

from robodojo_runtime import rigid_mass_profiles as profiles


VERSIONS = {"kit_version": "test-kit", "physics_extension": "test-physx", "usd_version": [0, 24, 5]}


@pytest.fixture
def inputs(tmp_path, monkeypatch):
    original = tmp_path / "official.usdz"
    original.write_bytes(b"original")
    derived = tmp_path / "derived.usdz"
    derived.write_bytes(b"conditioned")
    source = {"com": [.01, .02, .03], "quat": [1., 0., 0., 0.], "mass": .125, "inertia": [1., 0., 0., 0., 2., 0., 0., 0., 2.5]}
    explicit = {"principalAxes": [1., 0., 0., 0.]}
    applied = {"centerOfMass": [.01, .02, .03], "diagonalInertia": [1., 2., 2.5]}
    case = {"source": {"physical": source, "authored": explicit, "angular_velocity": [.1, .2, .3]},
            "candidate": {"authored": explicit}, "restored": {"physical": source.copy(), "authored": explicit,
                   "overrides": applied, "angular_velocity": [.1, .2, .3]}}
    spec = {"mass_kg": .125, "scale": [1, 1, 1], "instanceable": True}
    receipt = {"identity": {**VERSIONS, "source_sha256": profiles._digest(original)[0],
                "derived_sha256": profiles._digest(derived)[0], "instance_specs": [spec]},
               "mode": "verify", "before_attach_tick": 0, "first_readback_tick": 2, "end_tick": 14, "cases": [case]}
    target = tmp_path / "check.json"
    target.write_text(json.dumps(receipt))
    monkeypatch.setattr(profiles, "_versions", lambda: VERSIONS)
    return tmp_path, receipt, {derived.name: {"source": original.name, "receipt": target.name}}


def test_configured_alias_preserves_authored_and_unrelated_bodies(inputs, monkeypatch):
    root, receipt, config = inputs
    link = root / "alias.usdz"
    link.symlink_to(root / "derived.usdz")
    registry = profiles.RigidMassProfiles(root, config)
    authored = receipt["cases"][0]["source"]["authored"]
    monkeypatch.setattr(profiles, "_body_identity", lambda *unused: (np.ones(3), True, authored))
    writes = []
    monkeypatch.setattr(profiles, "_write", lambda prim, values: writes.append(values))
    body = SimpleNamespace(usd_path=str(link), mass=.125, usd_prim_path="/World/Body",
                           stage=SimpleNamespace(GetPrimAtPath=lambda unused: object()))
    registry.apply(body)
    assert writes == [receipt["cases"][0]["restored"]["overrides"]]
    body.usd_path = None
    registry.apply(body)
    body.usd_path = "official.usdz"
    registry.apply(body)
    assert len(writes) == 1


@pytest.mark.parametrize("change,match", [
    (lambda r: r["identity"].update(kit_version="other"), "version"),
    (lambda r: r["identity"].update(physics_extension="other"), "version"),
    (lambda r: r["identity"].update(usd_version=[1]), "version"),
    (lambda r: r["identity"].update(source_sha256="0" * 64), "SHA256"),
    (lambda r: r["identity"].update(derived_sha256="0" * 64), "SHA256"),
    (lambda r: r.update(mode="measure"), "completed"),
    (lambda r: r["cases"][0]["restored"]["overrides"].update(principalAxes=[1., 0., 0., 0.]), "authored"),
    (lambda r: r["cases"][0]["restored"]["overrides"].update(diagonalInertia=[0., 0., 0.]), "positive"),
    (lambda r: r["cases"][0]["restored"].update(angular_velocity=[1., 2., 3.]), "physical verification"),
    (lambda r: r["cases"][0]["restored"]["overrides"].update(centerOfMass=[1., 2., 3.]), "differ from the measured"),
])
def test_rejects_bad_version_hash_or_measurement(inputs, change, match):
    root, receipt, config = inputs
    change(receipt)
    (root / "check.json").write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match=match):
        profiles.RigidMassProfiles(root, config)


@pytest.mark.parametrize("scale,mass,instanced,authored", [
    ([1, 1, 1.02], .125, True, {"principalAxes": [1., 0., 0., 0.]}),
    ([1, 1, 1], .124, True, {"principalAxes": [1., 0., 0., 0.]}),
    ([1, 1, 1], .125, False, {"principalAxes": [1., 0., 0., 0.]}),
    ([1, 1, 1], .125, True, {"principalAxes": [0., 1., 0., 0.]}),
])
def test_requires_exact_calibrated_instance(inputs, monkeypatch, scale, mass, instanced, authored):
    root, _, config = inputs
    registry = profiles.RigidMassProfiles(root, config)
    monkeypatch.setattr(profiles, "_body_identity", lambda *unused: (np.array(scale), instanced, authored))
    monkeypatch.setattr(profiles, "_write", lambda *args: pytest.fail("Unexpected write"))
    body = SimpleNamespace(usd_path="derived.usdz", mass=mass, usd_prim_path="/Body",
                           stage=SimpleNamespace(GetPrimAtPath=lambda unused: object()))
    with pytest.raises(ValueError, match="No unique verified"):
        registry.apply(body)


def test_rejects_source_as_derived_and_duplicate_alias(inputs):
    root, _, config = inputs
    with pytest.raises(ValueError, match="distinct"):
        profiles.RigidMassProfiles(root, {"official.usdz": config["derived.usdz"]})
    (root / "alternate.usdz").symlink_to(root / "derived.usdz")
    with pytest.raises(ValueError, match="Duplicate"):
        profiles.RigidMassProfiles(root, {**config, "alternate.usdz": config["derived.usdz"]})


def test_duplicate_effective_case_cannot_apply(inputs, monkeypatch):
    root, receipt, config = inputs
    receipt["cases"] *= 2
    receipt["identity"]["instance_specs"] *= 2
    (root / "check.json").write_text(json.dumps(receipt))
    registry = profiles.RigidMassProfiles(root, config)
    monkeypatch.setattr(profiles, "_body_identity", lambda *unused: (np.ones(3), True, receipt["cases"][0]["source"]["authored"]))
    body = SimpleNamespace(usd_path="derived.usdz", mass=.125, usd_prim_path="/World/Body",
                           stage=SimpleNamespace(GetPrimAtPath=lambda unused: object()))
    with pytest.raises(ValueError, match="No unique verified"):
        registry.apply(body)


def test_replacement_or_retarget_never_skips_a_configured_body(inputs):
    root, _, config = inputs
    alias = root / "staged.usdz"
    alias.symlink_to(root / "derived.usdz")
    registry = profiles.RigidMassProfiles(root, {alias.name: config["derived.usdz"]})
    body = SimpleNamespace(usd_path=str(alias))
    alias.unlink()
    alias.symlink_to(root / "official.usdz")
    with pytest.raises(ValueError, match="redirected"):
        registry.apply(body)
    alias.unlink()
    alias.symlink_to(root / "derived.usdz")
    (root / "derived.usdz").write_bytes(b"different")
    with pytest.raises(ValueError, match="SHA256 changed"):
        registry.apply(body)


def test_live_composition_identity_mass_and_attach_guard(tmp_path, monkeypatch):
    import sys
    from types import ModuleType
    pytest.importorskip("pxr")
    from pxr import Gf, Usd, UsdGeom, UsdPhysics, UsdUtils

    timeline = SimpleNamespace(is_stopped=lambda: True)
    physics = SimpleNamespace(get_attached_stage=lambda: 0)
    omni = ModuleType("omni")
    omni.timeline = ModuleType("omni.timeline")
    omni.timeline.get_timeline_interface = lambda: timeline
    omni.physx = ModuleType("omni.physx")
    omni.physx.get_physx_simulation_interface = lambda: physics
    for module in (omni, omni.timeline, omni.physx):
        monkeypatch.setitem(sys.modules, module.__name__, module)

    def asset(name):
        path = tmp_path / name
        layer = Usd.Stage.CreateNew(str(path))
        root = UsdGeom.Xform.Define(layer, "/Asset").GetPrim()
        layer.SetDefaultPrim(root)
        UsdPhysics.RigidBodyAPI.Apply(root)
        UsdPhysics.MassAPI.Apply(root).CreateMassAttr(.125)
        layer.GetRootLayer().Save()
        return path

    selected, other = asset("selected.usda"), asset("other.usda")
    stage = Usd.Stage.CreateInMemory()
    cache = UsdUtils.StageCache.Get()
    stage_id = cache.Insert(stage)
    try:
        UsdGeom.SetStageMetersPerUnit(stage, 1.)
        parent = UsdGeom.Xform.Define(stage, "/RotatedParent")
        parent.AddRotateZOp().Set(37.)
        body = UsdGeom.Xform.Define(stage, "/RotatedParent/Body")
        prim = body.GetPrim()
        prim.GetReferences().AddReference(str(selected))
        body.AddScaleOp().Set(Gf.Vec3f(.5, 1., 2.))
        scale, native, authored = profiles._body_identity(prim, selected, .125)
        np.testing.assert_allclose(scale, [.5, 1., 2.])
        assert not native and authored == {}
        with pytest.raises(ValueError, match="composed mass"):
            profiles._body_identity(prim, selected, .25)
        with pytest.raises(ValueError, match="derived root"):
            profiles._body_identity(prim, other, .125)
        prim.GetReferences().AddReference(str(other))
        with pytest.raises(ValueError, match="exclusively"):
            profiles._body_identity(prim, selected, .125)
        physics.get_attached_stage = stage_id.ToLongInt
        with pytest.raises(ValueError, match="before the stage attaches"):
            profiles._body_identity(prim, selected, .125)
    finally:
        cache.Erase(stage)
