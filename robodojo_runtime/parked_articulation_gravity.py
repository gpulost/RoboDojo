"""Opt-in, reversible gravity suspension for inactive pooled articulations.

This changes no articulation enable flags and never advances the simulation.  The
caller must restore the selected actor before the existing saved-pose reset.
Live PhysX support still requires the separately bounded GPU fixture.
"""
from pxr import Usd, UsdPhysics
import torch


def _rigid_links(root):
    """Inspect nested instances too; PhysX gravity writes to proxies are unsafe."""
    for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
        if not prim.HasAPI(UsdPhysics.RigidBodyAPI):
            continue
        if prim.IsInstanceProxy():
            raise RuntimeError(f"Invalid articulation gravity state: instance proxy {prim.GetPath()}")
        yield prim


def prepare_gravity_schema_before_play(scene, lane):
    """Establish the schema's false fallback on otherwise unconfigured rigid links.

    This is an opt-in scene change: it must run before the first PhysX play.
    Existing authored gravity values are never rewritten.
    """
    from pxr import PhysxSchema

    missing=[]
    for obj in scene._articulation_objects[lane].values():
        root=scene.stage.GetPrimAtPath(obj.usd_prim_path)
        if not root or not root.IsValid():
            raise RuntimeError('Missing articulation root for gravity schema preparation')
        links=0
        for prim in _rigid_links(root):
            links+=1
            attr=prim.GetAttribute('physxRigidBody:disableGravity')
            value=attr.Get() if attr else None
            if attr and type(value) is bool and not attr.GetNumTimeSamples():
                continue
            if ((attr and attr.GetNumTimeSamples())
                    or prim.HasAPI(PhysxSchema.PhysxRigidBodyAPI)):
                raise RuntimeError(f'Invalid articulation gravity state: {prim.GetPath()}')
            missing.append(prim)
        if not links:
            raise RuntimeError('No rigid links in pooled articulation')
    added=[]
    for prim in missing:
        api=PhysxSchema.PhysxRigidBodyAPI.Apply(prim)
        attr=api.GetDisableGravityAttr() if api else None
        if not attr or attr.Get() is not False or attr.GetNumTimeSamples():
            raise RuntimeError(f'Could not establish gravity schema fallback: {prim.GetPath()}')
        added.append(str(prim.GetPath()))
    return added


class ParkedArticulationGravity:
    def __init__(self):
        self._parked = {}
        self._baseline = {}

    @staticmethod
    def _capture(obj):
        stage = obj.stage
        target = stage.GetEditTarget()
        layer = target.GetLayer()
        root = stage.GetPrimAtPath(obj.usd_prim_path)
        if not root or not root.IsValid():
            raise RuntimeError("Invalid articulation root for gravity suspension")
        records = []
        for prim in _rigid_links(root):
            attr = prim.GetAttribute("physxRigidBody:disableGravity")
            value = attr.Get() if attr else None
            if type(value) is not bool or attr.GetNumTimeSamples():
                raise RuntimeError(f"Missing or time-varying gravity attribute: {prim.GetPath()}")
            path = target.MapToSpecPath(attr.GetPath())
            spec = layer.GetPropertyAtPath(path)
            authored = bool(spec and spec.HasInfo("default"))
            records.append({"attr": attr, "path": path, "original": value,
                            "existed": bool(spec), "authored": authored,
                            "local_default": spec.GetInfo("default") if authored else None})
        if not records:
            raise RuntimeError("No rigid links in pooled articulation")
        return stage, target, layer, records

    @staticmethod
    def _restore(stage, target, layer, records):
        with Usd.EditContext(stage, target):
            for record in reversed(records):
                attr = record["attr"]
                if record["authored"]:
                    if not attr.Set(record["local_default"]):
                        raise RuntimeError(f"Cannot restore authored gravity: {attr.GetPath()}")
                else:
                    if not attr.Clear():
                        raise RuntimeError(f"Cannot clear gravity override: {attr.GetPath()}")
                    if not record["existed"]:
                        spec = layer.GetPropertyAtPath(record["path"])
                        if spec:
                            spec.owner.RemoveProperty(spec)
                if attr.Get() != record["original"]:
                    raise RuntimeError(f"Gravity readback differs after restore: {attr.GetPath()}")

    def park(self, obj):
        key = id(obj)
        if key in self._parked:
            raise RuntimeError("Articulation already parked")
        stage, target, layer, records = self._capture(obj)
        try:
            with Usd.EditContext(stage, target):
                for record in records:
                    if not record["attr"].Set(True) or record["attr"].Get() is not True:
                        raise RuntimeError(f"Gravity override not composed: {record['attr'].GetPath()}")
            obj.set_linear_velocity(torch.zeros(3, dtype=torch.float32))
            obj.set_angular_velocity(torch.zeros(3, dtype=torch.float32))
            obj.set_joint_velocities(torch.zeros_like(torch.as_tensor(obj.initial_joint_positions)))
        except Exception:
            self._restore(stage, target, layer, records)
            raise
        self._parked[key] = (stage, target, layer, records)
        self._baseline[key] = records

    def activate(self, obj):
        key = id(obj)
        if key not in self._parked:
            raise RuntimeError("Missing parked articulation gravity state")
        self._restore(*self._parked[key])
        del self._parked[key]

    def audit(self, obj, *, active):
        key = id(obj)
        if key not in self._baseline or (key in self._parked) == active:
            raise RuntimeError("Articulation gravity lifecycle differs from selected layout")
        rows = []
        for record in self._baseline[key]:
            actual = record["attr"].Get()
            expected = record["original"] if active else True
            if actual is not expected:
                raise RuntimeError(f"Gravity state differs for {record['attr'].GetPath()}")
            rows.append({"path": str(record["attr"].GetPath()), "original": record["original"],
                         "current": actual})
        return rows
