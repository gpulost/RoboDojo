"""Experimental native benchmark binding of the three press_by_number buttons.

The already-existing actors and original task reset are retained. No actor is
created, physics stepped or stability check skipped. Identity is label-specific,
including the two separate instances of model 2; unknown layouts fail closed.
"""
from collections.abc import Sequence
import math

from robodojo_runtime.native_articulation_rebind import _identity

EXPECTED = {'button0': 2, 'button1': 2, 'button2': 3}


def records(config):
    groups = config.get('Articulation', {})
    if set(groups) != {'SpringButton'} or len(groups['SpringButton']) != len(EXPECTED):
        raise ValueError('Native button rebind requires exactly three SpringButton actors')
    result = {}
    for record in groups['SpringButton']:
        label = record.get('label')
        if (label not in EXPECTED or label in result or record.get('category') != 'SpringButton'
                or type(record.get('category_idx')) is not int or record['category_idx'] != EXPECTED[label]
                or record.get('physics', {}).get('type') != 'articulation'):
            raise ValueError('Native button label or identity differs')
        for field, size in (('default_pos', 3), ('default_ori', 4)):
            value = record.get(field)
            if not isinstance(value, Sequence) or isinstance(value, (str, bytes)) or len(value) != size or not all(
                    isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) for x in value):
                raise ValueError(f'Invalid button {field}')
        if not any(record['default_ori']):
            raise ValueError('Invalid button quaternion')
        result[label] = record
    return result


def plan(previous_config, new_layout, collection):
    """Return verified resident paths in the new layout's record order."""
    previous, new = records(previous_config), records(new_layout)
    names = [previous[label].get('inst_name') for label in EXPECTED]
    if any(not isinstance(name, str) for name in names) or len(set(names)) != 3 or set(collection) != set(names):
        raise ValueError('Native button registry differs from prior layout')
    paths, bindings = [], {}
    for record in new_layout['Articulation']['SpringButton']:
        label = record['label']; old = previous[label]
        name, path = old['inst_name'], old.get('prim_path')
        obj = collection[name]
        if (_identity(old) != _identity(new[label]) or not isinstance(path, str)
                or getattr(obj, 'usd_prim_path', None) != path):
            raise ValueError('Native button identity or resident path differs')
        paths.append((path, name)); bindings[label] = obj
    return {'SpringButton': paths}, bindings


def apply(bindings, expanded_config):
    """Validate all expanded records before updating any resident wrapper."""
    expanded = records(expanded_config)
    if set(bindings) != set(EXPECTED):
        raise ValueError('Native button binding set differs')
    for label, record in expanded.items():
        obj = bindings[label]
        if record.get('prim_path') != obj.usd_prim_path:
            raise ValueError('Expanded button path differs from wrapper')
    for label, record in expanded.items():
        obj = bindings[label]
        obj.instance_config = record
        obj.default_pos = record['default_pos']
        obj.default_ori = record['default_ori']


def snapshot(env):
    """Read per-label state without advancing physics or consuming RNG."""
    import numpy as np
    manager = env.scene_manager.layout_manager
    tick = int(env.sim.sim.current_time_step_index)
    def values(value, size=None):
        if hasattr(value, 'detach'): value = value.detach().cpu().numpy()
        array = np.asarray(value, dtype=float).reshape(-1)
        if (size is not None and array.size != size) or not np.isfinite(array).all():
            raise ValueError('Invalid native button readback')
        return array.tolist()
    actors = {}
    for label in EXPECTED:
        name = manager.get_instance_name(0, label)
        obj = manager.get_scene_object(0, name)
        if obj is None: raise ValueError('Active native button missing during readback')
        pos, ori = obj.get_local_pose()
        row = dict(name=name, prim_path=obj.usd_prim_path, target_pos=values(obj.default_pos, 3),
                   target_ori=values(obj.default_ori, 4), pos=values(pos, 3), ori=values(ori, 4),
                   joint_initial=values(obj.initial_joint_positions), joint_pos=values(obj.get_joint_positions()),
                   joint_velocity=values(obj.get_joint_velocities()))
        if not row['joint_pos'] or len(row['joint_initial']) != len(row['joint_pos']) or len(
                row['joint_velocity']) != len(row['joint_pos']):
            raise ValueError('Native button joint readback is incomplete')
        actors[label] = row
    if int(env.sim.sim.current_time_step_index) != tick:
        raise ValueError('Native button readback advanced the physics tick')
    if len({row['name'] for row in actors.values()}) != len(EXPECTED):
        raise ValueError('Native button readback names are not unique')
    return {'physics_tick': tick, 'actors': actors}
