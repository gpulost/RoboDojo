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
