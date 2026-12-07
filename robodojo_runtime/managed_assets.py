# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Validate the explicit calibration for a managed RoboDojo asset tree."""

import hashlib
import json
from pathlib import Path


def _read_asset_manifest(path: Path) -> dict | None:
    def unique_items(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError(f"Duplicate key {key!r} in {path}")
            result[key] = value
        return result

    try:
        with path.open() as stream:
            value = json.load(stream, object_pairs_hook=unique_items)
    except FileNotFoundError:
        if path.is_symlink():
            raise ValueError(f"Broken managed asset manifest link: {path}") from None
        return None
    if not isinstance(value, dict):
        raise ValueError(f"Expected an object in managed asset manifest {path}")
    return value


def validate_managed_asset_profiles(assets_root: str | Path | None, task_config: dict) -> None:
    """Require explicit mass profiles for both formats of staged collider trees."""
    if not assets_root:
        return
    root = Path(assets_root)
    provenance = _read_asset_manifest(root / "derived-provenance.json")
    config = _read_asset_manifest(root / "asset-config.json")
    if provenance is None:
        # Some official roots also carry standalone material options.
        has_profiles = config and (
            str(config.get("schema", "")).startswith("robodojo.asset-profiles.")
            or any(
                isinstance(row, dict) and row.get("rigid_mass_profiles") for row in config.values()
            )
        )
        if not has_profiles:
            return
    if not provenance or not config:
        raise ValueError(
            f"Incomplete managed asset tree at {root}: expected provenance and asset config"
        )
    if "schema" in config:
        if config["schema"] not in {"robodojo.asset-profiles.v1", "robodojo.asset-profiles.v2-prebaked",
                                     "robodojo.asset-profiles.v3-dual-prebaked"} or set(config) != {
            "schema",
            "rigid_mass_profiles",
        }:
            raise ValueError(f"Unknown managed asset schema in {root}")
        expected = config.get("rigid_mass_profiles")
        if any(
            not isinstance(row, dict)
            or not isinstance(row.get("authorization"), dict)
            or row["authorization"].get("mass_receipt_sha256") != row.get("mass_receipt_sha256")
            for row in provenance.values()
        ):
            raise ValueError(f"Missing asset authorization in {root}/derived-provenance.json")
    else:
        task = task_config.get("task_name")
        entry = config.get(task)
        if not isinstance(entry, dict):
            raise ValueError(f"Managed asset tree {root} has no configuration for task {task!r}")
        if any(not isinstance(row, dict) or "authorization" in row for row in provenance.values()):
            raise ValueError(f"Managed asset provenance and legacy config disagree in {root}")
        expected = entry.get("rigid_mass_profiles")
    if not isinstance(expected, dict) or expected.keys() != provenance.keys():
        raise ValueError(f"Managed asset profiles disagree with provenance in {root}")
    if task_config.get("rigid_mass_profiles") != expected:
        raise ValueError(
            f"Managed asset tree {root} requires task_config.rigid_mass_profiles "
            "to match asset-config.json. Supply its explicit source and receipt paths."
        )
    dual = config.get("schema") == "robodojo.asset-profiles.v3-dual-prebaked"
    prebaked = dual or config.get("schema") == "robodojo.asset-profiles.v2-prebaked"
    for logical, pair in expected.items():
        required = {"receipt", "source", "derived", "bake_receipt"} if prebaked else {"receipt", "source"}
        if dual:
            required.add("false_receipt")
        if (
            not isinstance(pair, dict)
            or set(pair) != required
            or any(
                not isinstance(path, str) or not Path(path).is_absolute() for path in pair.values()
            )
        ):
            raise ValueError(f"Invalid managed asset profile for {logical} in {root}")
        receipt = Path(pair["receipt"])
        actual = hashlib.sha256(receipt.read_bytes()).hexdigest()
        if actual != provenance[logical].get("mass_receipt_sha256"):
            raise ValueError(
                f"Managed mass receipt differs from provenance for {logical} in {root}"
            )
        if prebaked:
            bake_receipt = Path(pair["bake_receipt"])
            row = provenance[logical]
            if hashlib.sha256(bake_receipt.read_bytes()).hexdigest() != row.get("bake_receipt_sha256"):
                raise ValueError(f"Managed bake receipt differs from provenance for {logical} in {root}")
            bake = _read_asset_manifest(bake_receipt)
            if (not bake or any(bake.get(field) != row.get(field) for field in
                                ("source_sha256", "derived_sha256", "baked_sha256", "mass_receipt_sha256"))
                    or not isinstance(row.get("baked_sha256"), str)):
                raise ValueError(f"Managed bake receipt differs from provenance for {logical} in {root}")
            if dual and hashlib.sha256(Path(pair["false_receipt"]).read_bytes()).hexdigest() != row.get("false_mass_receipt_sha256"):
                raise ValueError(f"Managed false mass receipt differs from provenance for {logical} in {root}")
