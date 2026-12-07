"""Experimental native benchmark binding for the single fill_egg_holder actor.

This module never creates an actor or advances simulation. It fails closed if
identity, registry, or layout multiplicity differ from the validated scope.
"""
from collections.abc import Mapping, Sequence
import json
import math


def _plain(value):
    if isinstance(value, Mapping):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        return [_plain(v) for v in value]
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    raise ValueError('Unsupported articulation identity value')


def _identity(record):
    value = {key: _plain(record.get(key)) for key in (
        'category', 'category_idx', 'type', 'scale', 'physics', 'visual', 'interaction_with_fluid')}
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(',', ':'))


def _only_holder(config):
    art = config.get('Articulation', {})
    if set(art) != {'egg_holder'} or len(art['egg_holder']) != 1:
        raise ValueError('Native articulation rebind requires exactly one egg_holder')
    record = art['egg_holder'][0]
    if (record.get('category') != 'egg_holder' or type(record.get('category_idx')) is not int
            or record['category_idx'] != 0 or record.get('physics', {}).get('type') != 'articulation'):
        raise ValueError('Native articulation rebind requires egg_holder model 0')
    return record


def plan(previous_config, new_layout, collection):
    """Return exact native paths and a binding; mutate nothing until validated."""
    old = _only_holder(previous_config)
    new = _only_holder(new_layout)
    if _identity(old) != _identity(new):
        raise ValueError('Native articulation identity differs between layouts')
    name, path = old.get('inst_name'), old.get('prim_path')
    if not isinstance(name, str) or not isinstance(path, str) or set(collection) != {name}:
        raise ValueError('Native articulation registry differs from prior layout')
    obj = collection[name]
    if getattr(obj, 'usd_prim_path', None) != path:
        raise ValueError('Native articulation path differs from prior layout')
    for field, size in (('default_pos', 3), ('default_ori', 4)):
        value = new.get(field)
        if not isinstance(value, (list, tuple)) or len(value) != size or not all(
                isinstance(v, (float, int)) and not isinstance(v, bool) and math.isfinite(v) for v in value):
            raise ValueError(f'Invalid articulation {field}')
    if not any(new['default_ori']):
        raise ValueError('Invalid articulation quaternion')
    return {'egg_holder': [(path, name)]}, obj


def apply(obj, expanded_config):
    """Bind the already-existing wrapper to the expanded current layout record."""
    new = _only_holder(expanded_config)
    if new['prim_path'] != obj.usd_prim_path:
        raise ValueError('Expanded articulation path differs from wrapper')
    obj.instance_config = new
    obj.default_pos = new['default_pos']
    obj.default_ori = new['default_ori']
