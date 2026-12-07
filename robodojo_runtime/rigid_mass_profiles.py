"""Apply explicit per-World mass calibrations to matching derived rigid instances."""
from collections.abc import Mapping
from hashlib import sha256
import json
import logging
import os
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)
_FIELDS = {"centerOfMass": 3, "principalAxes": 4, "diagonalInertia": 3}


def _stamp(stat):
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def _digest(path):
    digest = sha256()
    with path.open("rb") as source:
        initial = _stamp(os.fstat(source.fileno()))
        for block in iter(lambda: source.read(1 << 20), b""):
            digest.update(block)
        if _stamp(os.fstat(source.fileno())) != initial or _stamp(path.stat()) != initial:
            raise ValueError(f"Rigid asset changed while verifying {path}")
    return digest.hexdigest(), initial


def _versions():
    import omni.kit.app
    from pxr import Usd

    app = omni.kit.app.get_app()
    return {"kit_version": app.get_build_version(), "usd_version": list(Usd.GetVersion()),
            "physics_extension": app.get_extension_manager().get_enabled_extension_id("omni.physx")}


def _numbers(value, length):
    array = np.asarray(value, dtype=np.float64)
    if array.shape != (length,) or not np.isfinite(array).all():
        raise ValueError(f"Expected {length} finite mass profile values")
    return array


def _validate_case(spec, case):
    scale = _numbers(spec["scale"], 3)
    mass = float(spec["mass_kg"])
    if not np.isfinite(mass) or mass <= 0 or (scale <= 0).any() or type(spec["instanceable"]) is not bool:
        raise ValueError("Invalid mass profile instance configuration")
    src, restored = case["source"], case["restored"]
    authored, corrections = src["authored"], restored["overrides"]
    if not isinstance(authored, dict) or not isinstance(corrections, dict) or set(authored) - _FIELDS.keys():
        raise ValueError("Invalid authored rigid mass fields")
    if restored["authored"] != authored or case["candidate"]["authored"] != authored or set(corrections) != _FIELDS.keys() - authored.keys():
        raise ValueError("Mass profile would replace an authored field or omit an automatic field")
    for key, value in {**authored, **corrections}.items():
        data = _numbers(value, _FIELDS[key])
        if key == "diagonalInertia" and (data <= 0).any():
            raise ValueError("Diagonal inertia must be positive")
        if key == "principalAxes" and not np.isclose(np.linalg.norm(data), 1., atol=1e-6, rtol=0):
            raise ValueError("Principal axes must be a unit quaternion")
    a, b = src["physical"], restored["physical"]
    if (float(a["mass"]) != float(b["mass"]) or np.float32(mass) != float(a["mass"])
            or not np.allclose(_numbers(a["com"], 3), _numbers(b["com"], 3), rtol=0, atol=1e-7)
            or not np.allclose(_numbers(a["inertia"], 9), _numbers(b["inertia"], 9), rtol=1e-5, atol=1e-10)
            or not np.allclose(_numbers(src["angular_velocity"], 3), _numbers(restored["angular_velocity"], 3), atol=1e-6, rtol=1e-5)):
        raise ValueError("Mass profile failed its physical verification")
    original_axes = _numbers(a["quat"], 4)
    if not np.isclose(np.linalg.norm(original_axes), 1., atol=1e-6, rtol=0):
        raise ValueError("Invalid measured mass frame")
    w, x, y, z = original_axes / np.linalg.norm(original_axes)
    cross = np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])
    rotation = np.eye(3) + 2. * (w * cross + cross @ cross)
    diagonal = np.diag(rotation.T @ np.asarray(a["inertia"]).reshape(3, 3) @ rotation)
    if ("centerOfMass" in corrections and not np.allclose(np.asarray(corrections["centerOfMass"]) * scale, a["com"], rtol=1e-6, atol=1e-9)
            or "diagonalInertia" in corrections and not np.allclose(corrections["diagonalInertia"], diagonal, rtol=1e-5, atol=1e-10)
            or "principalAxes" in corrections and not np.isclose(abs(np.dot(corrections["principalAxes"], original_axes)), 1., atol=1e-6, rtol=0)):
        raise ValueError("Recorded overrides differ from the measured source mass properties")
    return scale, float(np.float32(mass)), spec["instanceable"], authored, corrections


def _verify_receipt(path, source, derived, versions):
    with path.open() as stream:
        receipt = json.load(stream)
    identity = receipt["identity"]
    if receipt.get("mode") != "verify" or receipt.get("before_attach_tick") != 0 or receipt["end_tick"] <= receipt["first_readback_tick"]:
        raise ValueError("Expected a completed pre-attach rigid mass verification receipt")
    if any(identity.get(key) != version for key, version in versions.items()):
        raise ValueError(f"Kit, PhysX or OpenUSD version mismatch for {path}")
    if source == derived or identity["source_sha256"] == identity["derived_sha256"]:
        raise ValueError("A rigid mass profile requires distinct source and derived packages")
    source_digest, source_stamp = _digest(source)
    derived_digest, derived_stamp = _digest(derived)
    if source_digest != identity["source_sha256"] or derived_digest != identity["derived_sha256"]:
        raise ValueError(f"Original or derived rigid asset SHA256 mismatch for {path}")
    specs, cases = identity["instance_specs"], receipt["cases"]
    if not isinstance(specs, list) or not isinstance(cases, list) or len(cases) != len(specs) or not cases:
        raise ValueError("Rigid mass profile has no matching measurement cases")
    cases = [_validate_case(spec, case) for spec, case in zip(specs, cases)]
    return cases, {source: (source_digest, source_stamp), derived: (derived_digest, derived_stamp)}


def _body_identity(prim, derived, declared_mass):
    import omni.timeline
    from omni.physx import get_physx_simulation_interface
    from pxr import UsdUtils

    stage = prim.GetStage()
    stage_id = UsdUtils.StageCache.Get().GetId(stage).ToLongInt()
    if stage_id <= 0 or not omni.timeline.get_timeline_interface().is_stopped() or get_physx_simulation_interface().get_attached_stage() == stage_id:
        raise ValueError("Rigid mass calibration must run before the stage attaches to PhysX")
    return _read_body_identity(prim, derived, declared_mass)


def _read_body_identity(prim, derived, declared_mass):
    """Read composition and mass fields without editing the stage."""
    from pxr import Ar, UsdGeom, UsdPhysics

    stage = prim.GetStage()
    if not prim.HasAPI(UsdPhysics.RigidBodyAPI) or UsdGeom.GetStageMetersPerUnit(stage) != 1 or UsdPhysics.GetStageKilogramsPerUnit(stage) != 1:
        raise ValueError("Rigid mass calibration requires a metre/kilogram rigid body")
    # Verify what the live stage composed as well as the loader's file argument.
    # Packaged specs can identify either the package or an inner root layer.
    local_layers = set(stage.GetLayerStack())
    sources = set()
    for spec in prim.GetPrimStack():
        if spec.layer not in local_layers and spec.path.IsRootPrimPath() and spec.layer.realPath:
            outer, _ = Ar.SplitPackageRelativePathOuter(spec.layer.realPath)
            sources.add(Path(outer).resolve())
    if sources != {derived}:
        raise ValueError(f"Rigid body {prim.GetPath()} did not compose the verified derived root layer {derived} exclusively")
    mass_attr = UsdPhysics.MassAPI(prim).GetMassAttr()
    if mass_attr.GetNumTimeSamples() or mass_attr.Get() != declared_mass:
        raise ValueError(f"No unique verified mass profile: loader mass {declared_mass} differs from composed mass {mass_attr.Get()}")
    matrix = np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(prim))[:3, :3]
    scale = np.linalg.norm(matrix, axis=1)
    if not np.isfinite(scale).all() or (scale <= 0).any():
        raise ValueError("Invalid composed rigid body scale")
    axes = matrix / scale[:, None]
    if not np.allclose(axes @ axes.T, np.eye(3), atol=1e-6, rtol=0) or np.linalg.det(axes) <= 0:
        raise ValueError("Mass calibration does not support shear or reflected body frames")
    authored = {}
    for name in _FIELDS:
        attr = prim.GetAttribute("physics:" + name)
        if attr.HasAuthoredValueOpinion():
            if attr.GetNumTimeSamples():
                raise ValueError("Animated rigid mass properties require separate calibration")
            value = attr.Get()
            if name == "principalAxes":
                value = [value.GetReal(), *value.GetImaginary()]
            authored[name] = list(value)
    return scale, prim.IsInstance(), authored


def _write(prim, corrections):
    from pxr import Gf, UsdPhysics

    api = UsdPhysics.MassAPI.Apply(prim)
    for key, value in corrections.items():
        if key == "centerOfMass":
            ok = api.CreateCenterOfMassAttr().Set(Gf.Vec3f(*value))
        elif key == "principalAxes":
            ok = api.CreatePrincipalAxesAttr().Set(Gf.Quatf(value[0], Gf.Vec3f(*value[1:])))
        else:
            ok = api.CreateDiagonalInertiaAttr().Set(Gf.Vec3f(*value))
        if not ok:
            raise RuntimeError(f"Cannot author {key} on {prim.GetPath()}")


class RigidMassProfiles:
    """Bind verified receipts to configured asset paths in one World."""

    def __init__(self, asset_root, options):
        if not isinstance(options, Mapping):
            raise ValueError("rigid_mass_profiles must map derived asset paths to source and receipt paths")
        self._root = Path(asset_root)
        self._cases = {}
        self._configured_paths = {}
        if not options:
            return
        versions = _versions()
        for asset, entry in options.items():
            if not isinstance(entry, Mapping) or set(entry) not in (
                    {"source", "receipt"}, {"source", "receipt", "derived", "bake_receipt"},
                    {"source", "receipt", "derived", "bake_receipt", "false_receipt"}):
                raise ValueError("Each rigid mass profile requires valid calibration paths")
            if not all(isinstance(v, str) and v for v in (asset, *entry.values())):
                raise ValueError("Rigid mass profile paths must be nonempty strings")
            current, source, receipt = ((self._root / p).resolve(strict=True) for p in (asset, entry["source"], entry["receipt"]))
            if current in self._cases:
                raise ValueError(f"Duplicate rigid mass profile for {current}")
            self._configured_paths[Path(os.path.abspath(self._root / asset))] = current
            if "bake_receipt" in entry:
                from .prebaked_mass_profiles import verify_prebaked_receipt
                previous = (self._root / entry["derived"]).resolve(strict=True)
                bake_receipt = (self._root / entry["bake_receipt"]).resolve(strict=True)
                alternate = (self._root / entry["false_receipt"]).resolve(strict=True) if "false_receipt" in entry else None
                cases, fingerprints = verify_prebaked_receipt(receipt, source, previous, current, bake_receipt, versions,
                                                               false_mass_receipt=alternate)
                self._cases[current] = (cases, fingerprints, "prebaked")
            else:
                cases, fingerprints = _verify_receipt(receipt, source, current, versions)
                self._cases[current] = (cases, fingerprints, "pre-attach")
            logger.info("Verified rigid mass calibration for %s from %s", current, receipt)

    def apply(self, body):
        if not body.usd_path:
            return
        logical = Path(os.path.abspath(self._root / body.usd_path))
        derived = logical.resolve()
        expected = self._configured_paths.get(logical)
        if expected is not None and derived != expected:
            raise ValueError(f"Configured rigid asset was redirected after verification: {logical}")
        profile = self._cases.get(derived)
        if profile is None:
            return
        candidates, fingerprints, mode = profile
        for path, (digest, stamp) in fingerprints.items():
            # A prebaked live stage must not silently accept a same-size rewrite
            # whose filesystem timestamp resolution hides the change.
            if mode == "prebaked" or _stamp(path.stat()) != stamp:
                current_digest, current_stamp = _digest(path)
                if current_digest != digest:
                    raise ValueError(f"Rigid asset SHA256 changed after verification: {path}")
                fingerprints[path] = (digest, current_stamp)
        prim = body.stage.GetPrimAtPath(body.usd_prim_path)
        mass = float(np.float32(body.mass))
        if mode == "prebaked":
            from .prebaked_mass_profiles import verify_prebaked_body
            verify_prebaked_body(prim, derived, mass, candidates, _read_body_identity)
            return
        scale, instanceable, authored = _body_identity(prim, derived, mass)
        matches = [corrections for dims, kg, native, original, corrections in candidates
                   if kg == mass and native == instanceable and original == authored
                   and np.allclose(scale, dims, rtol=1e-7, atol=1e-7)]
        if len(matches) != 1:
            raise ValueError(f"No unique verified rigid mass profile for {logical}, mass={mass}, scale={scale.tolist()}, instanceable={instanceable}")
        if matches[0]:
            _write(prim, matches[0])
