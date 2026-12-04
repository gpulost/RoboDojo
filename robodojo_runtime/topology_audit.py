"""Opt-in read-only diagnostics for native lane isolation. No render or physics step."""

from collections.abc import Mapping, Sequence
import hashlib
import json
import random

import numpy as np


def _digest(value, unsupported):
    def encode(item):
        if isinstance(item, np.generic):
            item = item.item()
        if item is None or isinstance(item, (str, int, float, bool)):
            return item
        if hasattr(item, "detach"):
            item = item.detach().cpu().numpy()
        if isinstance(item, np.ndarray):
            return ["array", item.dtype.str, item.shape, hashlib.sha256(item.tobytes()).hexdigest()]
        if isinstance(item, Mapping):
            return ["mapping", sorted([(encode(k), encode(v)) for k, v in item.items()],
                                      key=lambda pair: json.dumps(pair[0]))]
        if isinstance(item, Sequence):
            return ["sequence", [encode(v) for v in item]]
        if callable(item):
            # Identity detects a peer's reward function being replaced in this worker.
            unsupported.add("callable closure contents")
            return ["callable", getattr(item, "__qualname__", type(item).__name__), id(item)]
        unsupported.add(f"opaque value {type(item).__module__}.{type(item).__qualname__}")
        return ["opaque", type(item).__qualname__, id(item)]

    raw = json.dumps(encode(value), separators=(",", ":"), ensure_ascii=True).encode()
    return hashlib.sha256(raw).hexdigest()


def global_rng_state():
    import torch

    states = {"python": random.getstate(), "numpy": np.random.get_state(), "torch_cpu": torch.get_rng_state()}
    return {name: _digest(value, set()) for name, value in states.items()}


def _fixture_values(bindings, lane, *, verify=False, layout=None):
    from robodojo_runtime.layout_pool import FIXTURE_TYPES, fixture_key

    selected = bindings.active_fixtures[lane]
    if verify and selected != {kind: fixture_key(layout[kind]) for kind in FIXTURE_TYPES if kind in layout}:
        raise RuntimeError(f"Selected fixtures differ from authored layout in lane {lane}")
    values = {}
    for (kind, key), (_, _, transforms, index) in bindings.fixtures[lane].items():
        active = selected.get(kind) == key
        for i, (xform, position, rotation) in enumerate(transforms):
            pos, rot = xform.get_local_pose()
            visible = bool(xform.get_visibility())
            values[kind, key, i] = (active, visible, pos, rot)
            if verify:
                pos, rot = bindings._array(pos), bindings._array(rot)
                expected = bindings._array(position) if active else [0., 0., -20000. - 100. * index]
                orient = bindings._array(rotation)
                if (visible != active or not np.allclose(pos, expected, atol=1e-5, rtol=0)
                    or (active and not np.allclose(rot, orient if np.dot(rot, orient) >= 0 else -orient,
                                                   atol=1e-5, rtol=0))):
                    raise RuntimeError(f"Fixture visibility or transform differs in lane {lane} for {kind} slot {index}")
    return values


def _particle_state(bindings, lane, *, verify=False):
    values = {}
    for slot, (_, obj, _) in bindings.objects[lane].items():
        kind = slot[0]
        if kind not in ("Garment", "Fluid"):
            continue
        from pxr import Gf, PhysxSchema, UsdGeom

        active = slot in bindings.active[lane]
        prim = (obj.point_instancer.GetPrim() if kind == "Fluid" else
                obj.stage.GetPrimAtPath(obj.mesh_prim_path))
        enabled = PhysxSchema.PhysxParticleAPI(prim).GetParticleEnabledAttr().Get()
        values[slot, "enabled"] = enabled
        if verify and enabled != active:
            raise RuntimeError(f"Particle enable state differs for {kind} in lane {lane}")
        if not active:
            continue
        if kind == "Garment":
            velocities = np.asarray(UsdGeom.Mesh(prim).GetVelocitiesAttr().Get())
            if verify and (velocities.shape != np.asarray(obj.initial_points_positions).reshape(-1, 3).shape
                           or not np.allclose(velocities, 0, atol=1e-5, rtol=0)):
                raise RuntimeError(f"Garment rest velocities differ in lane {lane}")
        else:
            transform = Gf.Transform(obj.point_instancer.GetLocalTransformation())
            quat = transform.GetRotation().GetQuat()
            rotation = np.array([quat.GetReal(), *quat.GetImaginary()])
            scale = np.asarray(transform.GetScale())
            values[slot, "orientation"] = rotation
            values[slot, "scale"] = scale
            if verify:
                target = np.array(obj.init_ori, dtype=float, copy=True)
                target /= np.linalg.norm(target)
                if not (np.allclose(rotation, target if np.dot(rotation, target) >= 0 else -target,
                                    atol=1e-5, rtol=0) and
                        np.allclose(scale, np.asarray(obj.init_scale) * obj.visual_scale, atol=1e-5, rtol=0)):
                    raise RuntimeError(f"Fluid orientation or scale differs in lane {lane}")
    return values


def _per_lane_vectors(owner, lane, count):
    return {name: value[lane] for name, value in vars(owner).items()
            if isinstance(value, list) and len(value) == count}


def _task_fields(world, lane):
    env = world.env
    values = {name: getattr(env, name)[lane] for name in
              ("success", "end_flag", "take_action_cnt", "support_arm_action", "support_checked",
               "query_support_times", "pending_support_check", "push", "push_idx", "garage_env_lim_dis") if hasattr(env, name)}
    # Task label tables use [target][lane], trajectory payloads use [component][lane].
    for name in ("kong", "aim_label", "target_label", "target_place_tag"):
        if hasattr(env, name):
            values[name] = [row[lane] for row in getattr(env, name)]
    if hasattr(env, "traj"):
        # Imitation and mahjong own trajectories per lane; tic-tac-toe reads a shared piece/cell table.
        trajectory = env.traj
        if isinstance(trajectory, Mapping):
            values["lane_trajectory"] = {name: rows[lane] for name, rows in trajectory.items()}
        else:
            values["shared_trajectory"] = trajectory
    recorder = env.traj_recorder
    values["trajectory_recorder"] = {name: getattr(recorder, name).get(lane) for name in
                                     ("_visions", "_states", "_actions", "_meta")}
    values["terminated"] = world._terminated[lane]
    values["truncated"] = world._truncated[lane]
    values["episode"] = world._episode_metadata[lane]
    values["recorded_layout_id"] = getattr(env, "_episode_layout_ids", {}).get(lane)
    return values


def lane_state(world, lane):
    if not world._initialized[lane]:
        return {"lane": lane, "initialized": False, "digests": {}, "unsupported": ["uninitialized lane"]}
    from robodojo_runtime.shared_world import _export_state

    env = world.env
    bindings = env.scene_manager.shared_layouts
    bodies, robots, cameras = _export_state(env, lane)
    reward = env.reward_manager
    parser = reward.func_parser
    ctl = env.robot_manager.control_manager
    queue = ctl.control_queue[lane].control_seq
    with queue.mutex:
        controls = [item.control_info_dict for item in queue.queue]
    obs, desc = env.obs_manager, env.obs_manager.desc_manager
    values = {
        "rigid": bodies, "robot": robots, "camera": cameras,
        "nonrigid": (bindings.snapshot(lane), _particle_state(bindings, lane)), "fixtures": _fixture_values(bindings, lane),
        "reward": (_per_lane_vectors(reward, lane, env.num_envs), _per_lane_vectors(parser, lane, env.num_envs)),
        "controller": (ctl.prev_control[lane], controls, env.robot_manager.robot_origin_endpose[lane],
                       env.robot_manager.robot_init_joint[lane]), "task": _task_fields(world, lane),
        "rng": (world._layout_rngs[lane].getstate(), env.env_seeds[lane],
                env.current_env_seed_map.get(lane)),
        "observation": (obs.instruction[lane], desc.instruction[lane], desc.templates[lane], world._last_obs[lane]),
    }
    unsupported = {"renderer internal buffers", "PhysX solver and contact caches", "Kit, Warp and CUDA generator internals",
                   "parked rigid and inactive non-particle transforms", "fixture shader and collider internals"}
    digests = {name: _digest(value, unsupported) for name, value in values.items()}
    return {"lane": lane, "initialized": True, "digests": digests, "unsupported": sorted(unsupported)}


def finish_reset(world, selected, layouts, before, global_before):
    global_after = global_rng_state()
    if global_before is not None:
        changed_rngs = [name for name, state in global_before.items() if state != global_after[name]]
        if changed_rngs:
            raise RuntimeError(f"Warm reset changed process RNGs: {', '.join(changed_rngs)}")
    for lane, state in before.items():
        actual = lane_state(world, lane)
        changed = [name for name, value in state["digests"].items() if actual["digests"].get(name) != value]
        if changed:
            raise RuntimeError(f"Direct reset changed peer lane {lane} state groups: {', '.join(changed)}")
    bindings = world.env.scene_manager.shared_layouts
    for lane, layout in zip(selected, layouts, strict=True):
        _fixture_values(bindings, lane, verify=True, layout=layout)
        _particle_state(bindings, lane, verify=True)
        env = world.env
        if (env.take_action_cnt[lane] != 0 or env.end_flag[lane] or not env.success[lane]
            or world._terminated[lane] or world._truncated[lane]
            or not env.robot_manager.control_manager.control_queue[lane].is_empty()):
            raise RuntimeError(f"Selected task flags or control queue did not reset in lane {lane}")
    return {"selected": list(selected), "peer_lanes": list(before), "peers_unchanged": True,
            "restored_verified": True, "global_rng_before": global_before, "global_rng_after": global_after,
            "verified_fields": ["selected fixture keys, visibility and transforms", "active rigid transforms and velocities",
                                "robot root, joints and control targets", "camera reset transforms",
                                "native saved nonrigid readback", "embedded dynamic rigid body reset",
                                "particle enabled flags, cloth rest velocities, fluid orientation and scale",
                                "action counter, terminal flags and empty controller queue"],
            "unsupported": ["renderer internal buffers", "PhysX solver and contact caches", "Kit, Warp and CUDA generator internals",
                            "fixture shader and collider internals", "full selected manager initial-state oracle"]}
