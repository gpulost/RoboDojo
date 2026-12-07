"""Prebaked mass is a separate read-only candidate; original pre-attach guard remains."""
import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest

from robodojo_runtime import rigid_mass_profiles as profiles

VERSIONS = {"kit_version": "kit", "physics_extension": "physx", "usd_version": [0, 24, 5]}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def candidate(tmp_path, monkeypatch):
    source, previous, baked = [tmp_path / name for name in ("original.usdz", "derived.usdz", "baked.usdz")]
    for path, data in ((source, b"original"), (previous, b"derived"), (baked, b"baked")):
        path.write_bytes(data)
    physical = {"com": [.01, .02, .03], "quat": [1., 0., 0., 0.], "mass": .125,
                "inertia": [1., 0., 0., 0., 2., 0., 0., 0., 2.5]}
    applied = {"centerOfMass": [.01, .02, .03], "principalAxes": [1., 0., 0., 0.],
               "diagonalInertia": [1., 2., 2.5]}
    src = {"physical": physical, "authored": {}, "angular_velocity": [.1, .2, .3]}
    case = {"source": src, "candidate": {"authored": {}},
            "restored": {**src, "overrides": applied}}
    spec = {"mass_kg": .125, "scale": [1, 1, 1], "instanceable": True}
    receipt = {"identity": {**VERSIONS, "source_sha256": sha(source), "derived_sha256": sha(previous),
                            "instance_specs": [spec]}, "mode": "verify", "before_attach_tick": 0,
               "first_readback_tick": 2, "end_tick": 14, "cases": [case]}
    mass = tmp_path / "mass.json"
    mass.write_text(json.dumps(receipt))
    bake = {"schema": "robodojo-prebaked-mass-v1", "condition": "fold_baked", "source_sha256": sha(source),
            "derived_sha256": sha(previous), "baked_sha256": sha(baked), "mass_receipt_sha256": sha(mass),
            "instance_spec": spec, "original_authored": {}, "baked_fields": applied, "original_runtime": VERSIONS,
            "bake_usd_version": VERSIONS["usd_version"], "validation_level": "usd_baked_unverified_physics",
            "other_usd_layer_opinions_unchanged": True, "nonroot_members_unchanged": True, "physics_validated": False}
    bake_path = tmp_path / "bake.json"
    bake_path.write_text(json.dumps(bake))
    config = {baked.name: {"source": str(source), "derived": str(previous), "receipt": str(mass),
                           "bake_receipt": str(bake_path)}}
    monkeypatch.setattr(profiles, "_versions", lambda: VERSIONS)
    return tmp_path, config, bake, applied


def test_read_only_verification_after_attach_never_writes(candidate, monkeypatch):
    root, config, _, applied = candidate
    registry = profiles.RigidMassProfiles(root, config)
    monkeypatch.setattr(profiles, "_read_body_identity", lambda *args: (np.ones(3), True, applied))
    monkeypatch.setattr(profiles, "_body_identity", lambda *args: pytest.fail("pre-attach path called"))
    monkeypatch.setattr(profiles, "_write", lambda *args: pytest.fail("baked path wrote physics attributes"))
    body = SimpleNamespace(usd_path="baked.usdz", mass=.125, usd_prim_path="/Body",
                           stage=SimpleNamespace(GetPrimAtPath=lambda _: object()))
    registry.apply(body)
    registry.apply(body)


@pytest.mark.parametrize("change", [
    lambda b: b.update(baked_sha256="0"*64),
    lambda b: b.update(derived_sha256="0"*64),
    lambda b: b.update(mass_receipt_sha256="0"*64),
    lambda b: b.update(bake_usd_version=[0,26,11]),
    lambda b: b.update(validation_level="cpu_prototype_nonmatching_usd"),
    lambda b: b.update(other_usd_layer_opinions_unchanged=False),
    lambda b: b["baked_fields"].update(centerOfMass=[1, 2, 3]),
    lambda b: b["instance_spec"].update(scale=[2, 2, 2]),
])
def test_rejects_inconsistent_bake_identity(candidate, change):
    root, config, bake, _ = candidate
    change(bake)
    (root / "bake.json").write_text(json.dumps(bake))
    with pytest.raises(ValueError):
        profiles.RigidMassProfiles(root, config)


@pytest.mark.parametrize("scale,mass,instance,changed", [
    ([1.,1.,2.], .125, True, False), ([1.,1.,1.], .124, True, False),
    ([1.,1.,1.], .125, False, False), ([1.,1.,1.], .125, True, True),
])
def test_rejects_unverified_composed_instance(candidate, monkeypatch, scale, mass, instance, changed):
    root, config, _, applied = candidate
    registry = profiles.RigidMassProfiles(root, config)
    actual = dict(applied)
    if changed:
        actual["diagonalInertia"] = [2., 2., 2.5]
    monkeypatch.setattr(profiles, "_read_body_identity", lambda *args: (np.array(scale), instance, actual))
    monkeypatch.setattr(profiles, "_write", lambda *args: pytest.fail("baked path wrote physics attributes"))
    body = SimpleNamespace(usd_path="baked.usdz", mass=mass, usd_prim_path="/Body",
                           stage=SimpleNamespace(GetPrimAtPath=lambda _: object()))
    with pytest.raises(ValueError, match="No unique verified prebaked"):
        registry.apply(body)


@pytest.mark.parametrize("name", ["original.usdz", "derived.usdz", "baked.usdz", "mass.json", "bake.json"])
def test_rejects_post_validation_changes(candidate, name):
    root, config, _, _ = candidate
    registry = profiles.RigidMassProfiles(root, config)
    (root / name).write_bytes(b"changed")
    body = SimpleNamespace(usd_path="baked.usdz")
    with pytest.raises(ValueError, match="SHA256 changed"):
        registry.apply(body)


def make_false_receipt(root, config):
    false = json.loads((root/'mass.json').read_text())
    false['identity']['instance_specs'][0]['instanceable'] = False
    path = root/'mass-false.json'
    path.write_text(json.dumps(false))
    config['baked.usdz']['false_receipt'] = str(path)
    return false, path


def test_dual_profiles_accept_only_exact_verified_instance_modes(candidate, monkeypatch):
    root, config, _, applied = candidate
    make_false_receipt(root, config)
    registry = profiles.RigidMassProfiles(root, config)
    state = {'instance': False}
    monkeypatch.setattr(profiles, '_read_body_identity', lambda *args: (np.ones(3), state['instance'], applied))
    monkeypatch.setattr(profiles, '_write', lambda *args: pytest.fail('dual baked path wrote physics attributes'))
    body = SimpleNamespace(usd_path='baked.usdz', mass=.125, usd_prim_path='/Body',
                           stage=SimpleNamespace(GetPrimAtPath=lambda _: object()))
    registry.apply(body)
    state['instance'] = True
    registry.apply(body)
    (root/'mass-false.json').write_text('changed')
    with pytest.raises(ValueError, match='SHA256 changed'):
        registry.apply(body)


def test_explicit_baked_mass_requires_the_independently_verified_loader_value(candidate, monkeypatch):
    root, config, bake, applied = candidate
    make_false_receipt(root, config)
    bake.update(schema='robodojo-prebaked-mass-v2-explicit-mass', baked_mass_kg=.125,
                explicit_mass_only_usd_delta=True, predecessor_baked_sha256='a'*64,
                predecessor_receipt_sha256='b'*64)
    (root/'bake.json').write_text(json.dumps(bake))
    registry=profiles.RigidMassProfiles(root,config)
    monkeypatch.setattr(profiles, '_read_body_identity', lambda *args: (np.ones(3), False, applied))
    monkeypatch.setattr(profiles, '_write', lambda *args: pytest.fail('explicit baked path wrote physics attributes'))
    body=SimpleNamespace(usd_path='baked.usdz',mass=.125,usd_prim_path='/Body',
                         stage=SimpleNamespace(GetPrimAtPath=lambda _: object()))
    registry.apply(body)
    for invalid in (None, True, .126, float('nan')):
        bake['baked_mass_kg']=invalid
        (root/'bake.json').write_text(json.dumps(bake))
        with pytest.raises(ValueError, match='Explicit baked mass'):
            profiles.RigidMassProfiles(root,config)
    bake['baked_mass_kg']=.125
    for key,value in (('explicit_mass_only_usd_delta',False),('predecessor_baked_sha256','bad'),
                      ('predecessor_receipt_sha256','bad')):
        original=bake[key]
        bake[key]=value
        (root/'bake.json').write_text(json.dumps(bake))
        with pytest.raises(ValueError, match='Explicit baked mass'):
            profiles.RigidMassProfiles(root,config)
        bake[key]=original


@pytest.mark.parametrize('change', [
    lambda r: r['identity']['instance_specs'][0].update(instanceable=True),
    lambda r: r['identity']['instance_specs'][0].update(scale=[2,1,1]),
    lambda r: r['identity'].update(source_sha256='0'*64),
    lambda r: r['cases'][0]['restored']['overrides']['centerOfMass'].__setitem__(0, .3),
])
def test_dual_profiles_reject_mismatched_independent_receipt(candidate, change):
    root, config, _, _ = candidate
    false, path = make_false_receipt(root, config)
    change(false)
    path.write_text(json.dumps(false))
    with pytest.raises(ValueError):
        profiles.RigidMassProfiles(root, config)
