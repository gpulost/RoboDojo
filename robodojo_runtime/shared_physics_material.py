"""Experimental stage-local cache for immutable physics material parameters."""
import hashlib
import math

_stage_identifier = None
_materials = {}


def shared_material(stage, static_friction, dynamic_friction, restitution, *, factory, path_exists):
    global _stage_identifier
    stage_identifier = stage.GetRootLayer().identifier
    if stage_identifier != _stage_identifier:
        _materials.clear()
        _stage_identifier = stage_identifier
    values = tuple(float(x) for x in (static_friction, dynamic_friction, restitution))
    if not all(math.isfinite(x) for x in values):
        raise ValueError('shared physics material parameters must be finite')
    digest = hashlib.sha256(repr(values).encode()).hexdigest()[:24]
    prim_path = f'/World/robodojo_shared_physics_material_{digest}'
    # A USD layer identifier can be reused after a stage is closed. Reject a
    # stale cache entry rather than binding a material from the previous stage.
    if values in _materials and not path_exists(prim_path):
        del _materials[values]
    if values not in _materials:
        if path_exists(prim_path):
            raise RuntimeError('shared physics material path already exists')
        _materials[values] = factory(prim_path=prim_path, static_friction=values[0],
                                     dynamic_friction=values[1], restitution=values[2])
    return _materials[values]
