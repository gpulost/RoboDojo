"""Opt-in articulation readback for reset diagnostics; never advances simulation."""

import numpy as np


def _array(value):
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    result = np.array(value, copy=True)
    if not np.isfinite(result).all():
        raise RuntimeError("Non-finite articulation joint readback")
    return result


def read_active_joints(env, bindings):
    """Read wrapper and its PhysX tensor view, with explicit tick and identity."""
    tick = int(env.sim.sim.current_time_step_index)
    actors = []
    for lane, pool in enumerate(bindings.objects):
        for slot in sorted(bindings.active[lane]):
            if slot[0] != "Articulation":
                continue
            (path, name), obj, _ = pool[slot]
            view = obj._articulation_view._physics_view
            if view is None:
                raise RuntimeError("Active articulation lacks a physics tensor view")
            roots = [str(root) for root in view.prim_paths]
            if len(roots) != 1 or not (roots[0] == path or roots[0].startswith(path + "/")):
                raise RuntimeError("Articulation tensor view does not match the actor path")
            position = _array(view.get_dof_positions())
            velocity = _array(view.get_dof_velocities())
            initial = _array(obj.initial_joint_positions)
            wrapper = _array(obj.get_joint_positions())
            drives = {key: _array(getattr(view, "get_dof_" + key)()) for key in
                      ("position_targets", "velocity_targets", "actuation_forces")}
            if (position.ndim != 2 or position.shape[0] != 1 or
                    position[0].shape != initial.shape or velocity.shape != position.shape or
                    wrapper.shape != initial.shape or any(value.shape != position.shape
                                                          for value in drives.values())):
                raise RuntimeError("Unexpected articulation joint view shape")
            actors.append(dict(lane=lane, slot=list(slot), path=path, name=name,
                               view_type=type(view).__module__ + "." + type(view).__qualname__,
                               view_prim_paths=roots,
                               initial=initial.tolist(), wrapper_position=wrapper.tolist(),
                               view_position=position[0].tolist(), view_velocity=velocity[0].tolist(),
                               drives={key: value[0].tolist() for key, value in drives.items()}))
    after = int(env.sim.sim.current_time_step_index)
    if tick != after:
        raise RuntimeError("Joint readback advanced physics")
    return dict(tick_before=tick, tick_after=after, actors=actors,
                provenance="physics_tensor_view_getters; backend handle independently unverified")
