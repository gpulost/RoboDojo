"""Exercise collider-tree validation at public and native construction boundaries."""

import hashlib
import json
from unittest.mock import Mock

import pytest

from robodojo_runtime import bridge
from robodojo_runtime.managed_assets import validate_managed_asset_profiles


@pytest.fixture(params=["legacy", "v1"])
def tree(tmp_path, request):
    receipt = tmp_path / "calibration.json"
    receipt.write_bytes(b"verified mass")
    digest = hashlib.sha256(receipt.read_bytes()).hexdigest()
    key = "Assets/Object/body/object.usdz"
    profiles = {key: {"source": str(tmp_path / "official.usdz"), "receipt": str(receipt)}}
    record = {"mass_receipt_sha256": digest}
    if request.param == "v1":
        record["authorization"] = {"mass_receipt_sha256": digest}
        cfg = {"schema": "robodojo.asset-profiles.v1", "rigid_mass_profiles": profiles}
    else:
        cfg = {"task": {"rigid_mass_profiles": profiles}}
    (tmp_path / "asset-config.json").write_text(json.dumps(cfg))
    (tmp_path / "derived-provenance.json").write_text(json.dumps({key: record}))
    return tmp_path, profiles, receipt


@pytest.mark.parametrize("shared", [False, True])
def test_vector_rejects_missing_profiles_before_starting_workers(monkeypatch, tree, shared):
    root, profiles, _ = tree
    monkeypatch.setenv("ROBODOJO_ASSETS_ROOT", str(root))
    cfg = {"task_name": "task", "shared_world": shared}
    factory = Mock()
    monkeypatch.setattr(bridge, "_RemoteEnv", factory)
    with pytest.raises(ValueError, match="requires task_config.rigid_mass_profiles"):
        bridge.VectorEnv(cfg, 2, [0, 1])
    factory.assert_not_called()
    env = bridge.VectorEnv({**cfg, "rigid_mass_profiles": profiles}, 2, [0, 1])
    assert factory.call_count == (1 if shared else 2)
    env.close(False)


def test_native_honors_source_root_and_checks_receipt_before_isaac(monkeypatch, tree):
    root, profiles, receipt = tree
    monkeypatch.delenv("ROBODOJO_ASSETS_ROOT", raising=False)
    cfg = {"task_name": "task", "source_root": str(root)}
    with pytest.raises(ValueError, match="requires task_config.rigid_mass_profiles"):
        bridge.NativeEnv(cfg)
    cfg["rigid_mass_profiles"] = profiles
    validate_managed_asset_profiles(root, cfg)
    receipt.write_bytes(b"different calibration")
    with pytest.raises(ValueError, match="mass receipt differs"):
        bridge.NativeEnv(cfg)


def test_official_and_partial_trees(tmp_path):
    validate_managed_asset_profiles(tmp_path, {})
    (tmp_path / "asset-config.json").write_text('{"task":{"mdl_export_overrides":{}}}')
    validate_managed_asset_profiles(tmp_path, {})
    (tmp_path / "asset-config.json").write_text('{"schema":"robodojo.asset-profiles.v1"}')
    with pytest.raises(ValueError, match="Incomplete managed asset tree"):
        validate_managed_asset_profiles(tmp_path, {})


def test_prebaked_manifest_binds_both_receipts_and_exact_config(tmp_path):
    mass, bake = tmp_path / "mass.json", tmp_path / "bake.json"
    mass.write_bytes(b"mass")
    key = "Assets/Object/body/object.usdz"
    profiles = {key: {"source": str(tmp_path / "source.usdz"), "derived": str(tmp_path / "derived.usdz"),
                      "receipt": str(mass), "bake_receipt": str(bake)}}
    mass_sha = hashlib.sha256(mass.read_bytes()).hexdigest()
    bake_data = {"source_sha256": "2" * 64, "derived_sha256": "3" * 64,
                 "baked_sha256": "1" * 64, "mass_receipt_sha256": mass_sha}
    bake.write_text(json.dumps(bake_data))
    data = {key: {**bake_data, "bake_receipt_sha256": hashlib.sha256(bake.read_bytes()).hexdigest(),
                  "authorization": {"mass_receipt_sha256": mass_sha}}}
    (tmp_path / "asset-config.json").write_text(json.dumps({"schema": "robodojo.asset-profiles.v2-prebaked",
                                                            "rigid_mass_profiles": profiles}))
    (tmp_path / "derived-provenance.json").write_text(json.dumps(data))
    validate_managed_asset_profiles(tmp_path, {"task_name": "task", "rigid_mass_profiles": profiles})
    with pytest.raises(ValueError, match="requires task_config.rigid_mass_profiles"):
        validate_managed_asset_profiles(tmp_path, {"task_name": "task", "rigid_mass_profiles": {}})
    data[key]["baked_sha256"] = "4" * 64
    (tmp_path / "derived-provenance.json").write_text(json.dumps(data))
    with pytest.raises(ValueError, match="bake receipt differs"):
        validate_managed_asset_profiles(tmp_path, {"task_name": "task", "rigid_mass_profiles": profiles})
    data[key]["baked_sha256"] = bake_data["baked_sha256"]
    (tmp_path / "derived-provenance.json").write_text(json.dumps(data))
    bake.write_bytes(b"other")
    with pytest.raises(ValueError, match="bake receipt differs"):
        validate_managed_asset_profiles(tmp_path, {"task_name": "task", "rigid_mass_profiles": profiles})


def test_dual_manifest_requires_independent_receipt_hash(tmp_path):
    mass,bake,false=[tmp_path/name for name in ('mass.json','bake.json','false.json')]
    mass.write_bytes(b'mass')
    false.write_bytes(b'false')
    sha=lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    key='Assets/Object/body/object.usdz'
    data={'source_sha256':'2'*64,'derived_sha256':'3'*64,'baked_sha256':'1'*64,'mass_receipt_sha256':sha(mass)}
    bake.write_text(json.dumps(data))
    provenance={key:{**data,'bake_receipt_sha256':sha(bake),'false_mass_receipt_sha256':sha(false),
                     'authorization':{'mass_receipt_sha256':sha(mass)}}}
    profile={key:{'source':str(tmp_path/'source'),'derived':str(tmp_path/'derived'),'receipt':str(mass),
                  'bake_receipt':str(bake),'false_receipt':str(false)}}
    (tmp_path/'asset-config.json').write_text(json.dumps({'schema':'robodojo.asset-profiles.v3-dual-prebaked',
                                                          'rigid_mass_profiles':profile}))
    (tmp_path/'derived-provenance.json').write_text(json.dumps(provenance))
    validate_managed_asset_profiles(tmp_path,{'rigid_mass_profiles':profile})
    false.write_bytes(b'wrong')
    with pytest.raises(ValueError,match='false mass receipt differs'):
        validate_managed_asset_profiles(tmp_path,{'rigid_mass_profiles':profile})
