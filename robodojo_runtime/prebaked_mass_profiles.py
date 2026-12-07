"""Verify pre-baked rigid mass properties without writing to a live physics stage.

This opt-in candidate does not replace the pre-attach guard for the existing
runtime calibration path. It binds baked files to the original calibrated case
and validates every instantiated body using read-only USD composition.
"""
import json
from pathlib import Path
import re

import numpy as np

from .rigid_mass_profiles import _digest, _verify_receipt

SCHEMA = "robodojo-prebaked-mass-v1"
EXPLICIT_MASS_SCHEMA = "robodojo-prebaked-mass-v2-explicit-mass"
FIELDS = {"centerOfMass", "principalAxes", "diagonalInertia"}


def _same_fields(left, right):
    return isinstance(left, dict) and isinstance(right, dict) and left.keys() == right.keys() and all(
        np.array_equal(np.asarray(left[key], dtype=np.float32), np.asarray(right[key], dtype=np.float32))
        for key in left
    )


def verify_prebaked_receipt(mass_receipt, source, derived, baked, bake_receipt, versions,
                            false_mass_receipt=None):
    """Verify a true profile and, optionally, its independently measured false profile."""
    mass_sha, mass_stamp = _digest(mass_receipt)
    cases, fingerprints = _verify_receipt(mass_receipt, source, derived, versions)
    baked_sha, baked_stamp = _digest(baked)
    bake_sha, bake_stamp = _digest(bake_receipt)
    with Path(bake_receipt).open() as stream:
        record = json.load(stream)
    with Path(mass_receipt).open() as stream:
        original = json.load(stream)
    if _digest(bake_receipt) != (bake_sha, bake_stamp) or _digest(mass_receipt) != (mass_sha, mass_stamp):
        raise ValueError("Mass or bake receipt changed while reading")
    if (record.get("schema") not in (SCHEMA, EXPLICIT_MASS_SCHEMA) or record.get("condition") != "fold_baked"
            or record.get("source_sha256") != fingerprints[source][0]
            or record.get("derived_sha256") != fingerprints[derived][0]
            or record.get("baked_sha256") != baked_sha or baked_sha in {fingerprints[source][0], fingerprints[derived][0]}
            or record.get("mass_receipt_sha256") != mass_sha
            or record.get("original_runtime") != versions or record.get("bake_usd_version") != versions["usd_version"]
            or record.get("validation_level") != "usd_baked_unverified_physics"
            or record.get("other_usd_layer_opinions_unchanged") is not True
            or record.get("nonroot_members_unchanged") is not True or record.get("physics_validated") is not False):
        raise ValueError("Baked mass asset, receipt, provenance or runtime version differs")
    if len(cases) != 1 or original["identity"].get("instance_specs") != [record.get("instance_spec")]:
        raise ValueError("Baked mass requires exactly one calibrated instance profile")
    scale, _, instanced, authored, corrections = cases[0]
    baked_mass = record.get("baked_mass_kg")
    if record["schema"] == SCHEMA:
        if "baked_mass_kg" in record:
            raise ValueError("Legacy prebake receipt cannot declare an explicit mass")
    elif (type(baked_mass) not in (int, float) or not np.isfinite(baked_mass)
          or float(np.float32(baked_mass)) != cases[0][1]
          or record.get("explicit_mass_only_usd_delta") is not True
          or any(not re.fullmatch(r"[0-9a-f]{64}", str(record.get(k, ""))) for k in
                 ("predecessor_baked_sha256", "predecessor_receipt_sha256"))
          or record["predecessor_baked_sha256"] == baked_sha):
        raise ValueError("Explicit baked mass differs from the verified loader mass")
    if (not np.array_equal(scale, np.ones(3)) or instanced is not True or authored != {}
            or set(corrections) != FIELDS or record.get("original_authored") != authored
            or not _same_fields(record.get("baked_fields"), corrections)):
        raise ValueError("Baked mass fields differ from the validated profile")
    if false_mass_receipt is not None:
        false_mass_receipt = Path(false_mass_receipt)
        if false_mass_receipt == mass_receipt:
            raise ValueError("False instance calibration must be independent")
        false_sha, false_stamp = _digest(false_mass_receipt)
        false_cases, false_files = _verify_receipt(false_mass_receipt, source, derived, versions)
        if _digest(false_mass_receipt) != (false_sha, false_stamp) or len(false_cases) != 1:
            raise ValueError("False instance receipt changed or has ambiguous cases")
        false_scale, false_mass, false_instance, false_authored, false_corrections = false_cases[0]
        if (false_instance is not False or not np.array_equal(false_scale, scale)
                or false_mass != cases[0][1] or false_authored != authored
                or not _same_fields(false_corrections, corrections)
                or any(false_files.get(path) != fingerprints[path] for path in (source, derived))):
            raise ValueError("False instance calibration does not match baked fields")
        cases = [*cases, *false_cases]
        fingerprints[false_mass_receipt] = (false_sha, false_stamp)
    fingerprints.update({baked: (baked_sha, baked_stamp), mass_receipt: (mass_sha, mass_stamp),
                         bake_receipt: (bake_sha, bake_stamp)})
    return cases, fingerprints


def verify_prebaked_body(prim, baked, mass, cases, read_identity):
    """Check the composed instance and its baked values; never mutate PhysX/USD."""
    scale, instanceable, authored = read_identity(prim, baked, mass)
    matches = [True for dims, kg, native, original, corrections in cases
               if kg == mass and native == instanceable
               and np.allclose(scale, dims, rtol=1e-7, atol=1e-7)
               and _same_fields(authored, {**original, **corrections})]
    if len(matches) != 1:
        raise ValueError(f"No unique verified prebaked rigid mass profile for {baked}, mass={mass}, "
                         f"scale={scale.tolist()}, instanceable={instanceable}")
