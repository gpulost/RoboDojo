"""Opt-in, read-only reset diagnostics; never advances the simulation clock."""
from __future__ import annotations

import numpy as np


def _list(value):
    if hasattr(value, 'detach'):
        value = value.detach().cpu().numpy()
    return np.asarray(value).tolist()


def snapshot(env, lanes):
    """Record independent PhysX joint/link, active-object and fresh USD transforms."""
    import omni.usd
    from pxr import Usd, UsdGeom
    from robodojo_runtime.shared_world import _active_rigid_bodies, _as_numpy

    stage = omni.usd.get_context().get_stage()
    result = {'lanes': {}, 'use_fabric': bool(env.use_fabric),
              'sim_time': float(env.sim.sim.current_time),
              'note': 'read-only snapshot; PhysX quaternions follow backend conventions; USD matrices are fresh XformCache'}
    manager = env.camera_manager
    for lane in lanes:
        row = {'action_count': int(env.take_action_cnt[lane]), 'robots': [], 'cameras': [], 'objects': []}
        for actor in env.robot_manager.robot_key:
            view = actor.root_physx_view
            robot = {'dof_positions': _list(view.get_dof_positions()[lane]),
                     'root_transform': _list(view.get_root_transforms()[lane]),
                     'body_names': list(actor.body_names)}
            try:
                robot['link_transforms'] = _list(view.get_link_transforms()[lane])
            except Exception as error:
                robot['link_transforms_error'] = f'{type(error).__name__}: {error}'
            row['robots'].append(robot)
        for identity, obj in _active_rigid_bodies(env.scene_manager, lane).items():
            pos, rot = obj.get_world_pose()
            row['objects'].append({'identity': list(identity), 'position': _list(pos), 'orientation': _list(rot)})
        for index, camera_path in enumerate(manager.cameras_xform_path[lane]):
            # Fresh cache per camera avoids stale composed transform snapshots.
            cache = UsdGeom.XformCache(Usd.TimeCode.Default())
            prim = stage.GetPrimAtPath(camera_path)
            if not prim.IsValid():
                raise RuntimeError(f'camera prim does not exist: {camera_path}')
            chain, cur = {}, prim
            while cur.IsValid() and str(cur.GetPath()).startswith(f'/World/envs/env_{lane}'):
                path = str(cur.GetPath())
                chain[path] = _list(cache.GetLocalToWorldTransform(cur))
                cur = cur.GetParent()
            children = {}
            for child in Usd.PrimRange(prim):
                if child.IsA(UsdGeom.Camera):
                    children[str(child.GetPath())] = _list(cache.GetLocalToWorldTransform(child))
            local_pos, local_rot = manager.cameras_xform[lane][index].get_local_pose()
            row['cameras'].append({'name': manager.camera_names[lane][index], 'mount_path': camera_path,
                'local_position': _list(local_pos), 'local_orientation': _list(local_rot),
                'usd_ancestor_world_matrices': chain, 'usd_camera_world_matrices': children})
        result['lanes'][str(lane)] = row
    return result
