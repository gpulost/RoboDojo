"""Inventory of saved scene objects for one task in a resident World."""

from collections import Counter
from copy import deepcopy
import json
import math

OBJECT_TYPES = ("Rigid", "Dynamic", "Geometry", "Articulation", "Garment", "Fluid")
FIXTURE_TYPES = ("Room", "Ground", "Table", "Light")


def fixture_key(config):
    return json.dumps(config, sort_keys=True, allow_nan=False, separators=(",", ":"))


def iter_slots(layout):
    """Yield a distinct native wrapper for each simultaneous instance of a model."""
    counts = Counter()
    for kind in OBJECT_TYPES:
        for category, records in layout.get(kind, {}).items():
            for record in records:
                model = record["category_idx"]
                if type(model) is not int or record.get("category", category) != category:
                    raise ValueError(f"Invalid {kind} catalog record in {category}")
                if record.get("physics", {}).get("type", "rigid") != kind.lower():
                    raise ValueError(f"Saved {kind} object {category} has incompatible physics type")
                for field, size in (("default_pos", 3), ("default_ori", 4), ("scale", 3)):
                    value = record.get(field)
                    if value is not None and (len(value) != size or not all(map(math.isfinite, value))):
                        raise ValueError(f"Invalid {field} for {kind} {category}")
                if not any(record.get("default_ori", (1, 0, 0, 0))):
                    raise ValueError(f"Zero quaternion for {kind} {category}")
                properties = {key: record[key] for key in
                              ("type", "scale", "physics", "visual", "interaction_with_fluid") if key in record}
                identity = (kind, category, model, fixture_key(properties))
                slot = (*identity, counts[identity])
                counts[identity] += 1
                yield slot, record


def require_rigid_stage(stage):
    """Check native schemas too, since referenced USD can author embedded physics."""
    from pxr import Usd
    for prim in Usd.PrimRange.Stage(stage, Usd.TraverseInstanceProxies()):
        schemas = [prim.GetTypeName(), *prim.GetAppliedSchemas()]
        if any(s.startswith(("PhysxParticle", "PhysxDeformable", "OmniPhysicsDeformable")) for s in schemas):
            raise ValueError(f"CPU rigid dynamics cannot simulate GPU-only physics at {prim.GetPath()}")


class SavedLayoutPool:
    """Cold scene topology and deterministic native-wrapper bindings for later resets."""

    def __init__(self, layouts):
        self.objects = {}
        self.fixtures = {kind: {} for kind in FIXTURE_TYPES}
        self.background = None
        for i, layout in enumerate(layouts):
            if i == 0:
                self.background = deepcopy(layout.get("Background"))
            self._check_layout(layout)
            for slot, record in iter_slots(layout):
                self.objects.setdefault(slot, record)
            for kind in FIXTURE_TYPES:
                if kind in layout:
                    self.fixtures[kind].setdefault(fixture_key(layout[kind]), layout[kind])

    def require_rigid_dynamics(self):
        for kind, category, *_ in self.objects:
            if kind in {"Fluid", "Garment"}:
                raise ValueError(f"CPU rigid dynamics cannot simulate {kind} object {category}")

    def _check_layout(self, layout):
        unknown = layout.keys() - set(OBJECT_TYPES + FIXTURE_TYPES + ("Background",))
        if unknown:
            raise ValueError(f"Unknown saved scene sections: {sorted(unknown)}")
        if layout.get("Background") != self.background:
            raise ValueError("The shared World has one background and requires matching HDR settings")

    def validate(self, layout):
        self._check_layout(layout)
        for slot, _ in iter_slots(layout):
            if slot not in self.objects:
                raise ValueError(f"Object absent from preallocated {slot[0]} catalog: {slot[1:3]}")
        for kind in FIXTURE_TYPES:
            if kind in layout and fixture_key(layout[kind]) not in self.fixtures[kind]:
                raise ValueError(f"Missing preallocated {kind} fixture")

    def cold_layout(self, first):
        layout = {k: deepcopy(v) for k, v in first.items() if k not in OBJECT_TYPES}
        for index, (slot, record) in enumerate(self.objects.items()):
            kind, category = slot[:2]
            pooled = deepcopy(record)
            pooled["default_pos"] = [0., 0., -1000. - index * 10.]
            layout.setdefault(kind, {}).setdefault(category, []).append(pooled)
        return layout
