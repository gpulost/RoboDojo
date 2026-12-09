"""One Isaac scene with independent RoboDojo episode boundaries."""

from .perf_trace import phase, traced, record_process_memory
from . import zero_delay
from .layout_pool import SavedLayoutPool, iter_slots
from contextlib import contextmanager, nullcontext

from copy import deepcopy
import hashlib
import logging
import multiprocessing
import os
import random
import socket
import threading
import time
import traceback

import numpy as np

from robodojo_runtime.bridge import (
    JOINT_KEYS,
    NativeEnv,
    _control_info_from_action,
    _reset_layouts,
    _shared_world_camera_mode,
    _training_observation,
)
from robodojo_runtime.worker_lifecycle import (
    FramedSocket,
    _guard_parent_death,
    finish_candidate,
    open_pidfd,
    shared_timeouts,
    camera_timeout,
)
from robodojo_runtime.camera_readiness import CandidateCameraTimeout

_FIXTURE_KEYS = ("Geometry", "Room", "Table", "Ground", "Background")
_CAMERA_READY_TIMEOUT = 30
_CAMERA_READY_ATTEMPTS = 20
_BOTTLE_MODELS = {0, 2, 5, 22, 25, 41, 50, 55, 59, 60}
_RANDOM_STABILITY_ATTEMPTS = 8
# Each resident World has its own process. Count actual spawns at their source.
_candidate_processes_started = 0
logger = logging.getLogger(__name__)


class _CandidateCleanupError(RuntimeError):
    pass


class _CandidateUnstable(RuntimeError):
    def __init__(self, lanes, detail):
        super().__init__(detail)
        self.lanes = tuple(lanes)


class RandomSceneUnstableExhausted(RuntimeError):
    """Random scene selection exhausted its stability budget."""


def _pooled_geometry(config):
    """Opt in to shared USD prototypes for the general pickup fixed pool."""
    mode = config.get("shared_world_pooled_geometry", "reference")
    if mode not in ("reference", "native_instance"):
        raise ValueError(f"Unsupported pooled geometry: {mode!r}")
    if (mode == "native_instance" and config.get("shared_world_reset_mode") != "reset_dr_fast"
            and config.get("task_name") != "general_pickup"):
        raise ValueError("Native instance pools require direct reset or the legacy pickup candidate")
    audit = config.get("shared_world_pool_audit", False)
    if type(audit) is not bool or (audit and mode != "native_instance"):
        raise ValueError("Pool audit requires native_instance and a boolean flag")
    return mode


def _step_extra_captures(config):
    """Opt-in bounded extra read/render cycles for every observation boundary."""
    value = config.get("shared_world_capture_extra_reads", 0)
    if type(value) is not int or not 0 <= value <= 8:
        raise ValueError("shared_world_capture_extra_reads must be an integer from 0 through 8")
    return value


def _warm_reset_extra_captures(config):
    """Extra read/render cycles after an already initialized lane resets.

    In async 'render' capture mode, tiled camera readback lags by one render
    frame, so defaulting to 1 extra capture flushes the previous episode's
    final frame. Synchronized 'zero_delay' capture has zero frame lag and
    defaults to 0.
    """
    default = 0 if config.get("shared_world_capture_mode", "render") == "zero_delay" else 1
    value = config.get("shared_world_warm_reset_extra_captures", default)
    if type(value) is not int or not 0 <= value <= 8:
        raise ValueError("shared_world_warm_reset_extra_captures must be an integer from 0 through 8")
    return value


def _as_numpy(value):
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.array(value, copy=True)


def _reset_validated(env, layouts, seeds):
    from utils.cluttered_generator import UnStableError

    try:
        _reset_layouts(env, layouts, seeds, retry_candidate_camera=True)
    except UnStableError as error:
        unstable = [i for i, success in enumerate(env.success) if not success]
        if unstable:
            raise _CandidateUnstable(unstable, traceback.format_exc()) from error
        raise
    unstable = [i for i, success in enumerate(env.success) if not success]
    if unstable:
        raise _CandidateUnstable(unstable, f"UnStableError: Unstable scene in reset candidate lanes {unstable}")


def _active_rigid_bodies(scene, lane):
    bodies = {}
    for record in scene.layout_manager.get_layout_records(lane, "Rigid"):
        obj = scene._rigid_and_dynamic_objects[lane][record["inst_name"]]
        label = record.get("label")
        key = ((label, record["category_idx"]) if label is not None else
               (None, "Clutter" if record.get("type") == "cluttered" else "Rigid",
                obj.model_name, record["category_idx"]))
        if hasattr(scene, "shared_layouts"):
            # Instance names come from the resident pool and stay stable even for
            # repeated, unlabeled copies of the same model.
            key = record["inst_name"]
        elif key in bodies:
            raise ValueError(f"Duplicate active shared body identity {key}")
        bodies[key] = obj
    return bodies


def _settled_cloth_cache_by_layout(config):
    value = config.get("shared_world_cloth_cache_by_layout", False)
    if type(value) is not bool:
        raise ValueError("shared_world_cloth_cache_by_layout must be boolean")
    return value


def _settled_cloth_key(env, config, layout, seed):
    """Bind a candidate to the selected task, layouts, source assets and runtime."""
    from pathlib import Path
    from robodojo_runtime import assets_root
    from robodojo_runtime.settled_cloth import (
        assets_fingerprint,
        assets_fingerprint_direct,
        identity,
        runtime_fingerprint,
        snapshot_config_identity,
    )
    from utils.path import resolve_path

    root = assets_root()
    selected = []
    garment_count = 0
    for slot, record in iter_slots(layout):
        kind, category = slot[:2]
        garment_count += kind == "Garment"
        selected.append(Path(env.scene_manager.layout_manager.get_saved_object_usd_path(kind, category, record)))
        visual = record.get("visual", {})
        for key in ("visual_usd_path", "visual_mdl_path"):
            value = visual.get(key)
            if value:
                selected.append(Path(resolve_path(value)))
    if garment_count != 1:
        raise ValueError("Settled cloth reset requires exactly one garment in the selected layout")
    manifest = config.get("shared_world_cloth_asset_manifest")
    expected = config.get("shared_world_cloth_asset_manifest_sha256")
    if manifest is None and expected is None:
        assets = assets_fingerprint_direct(root, selected)
    elif isinstance(manifest, str) and isinstance(expected, str):
        assets = assets_fingerprint(root, manifest, expected, selected)
    else:
        raise ValueError("Settled cloth reset requires both asset manifest path and SHA256 when manifest pinning is used")
    effective_seed = 0 if _settled_cloth_cache_by_layout(config) else seed
    return identity(config.get("task_name"), layout, effective_seed, assets,
                    {"task_config": snapshot_config_identity(config),
                     "runtime_python_sha256": runtime_fingerprint()})


def _capture_settled_cloth(env, lane):
    garments = list(env.scene_manager._garment_objects[lane].values())
    if len(garments) != 1:
        raise RuntimeError("Native settled-cloth candidate must contain exactly one active garment")
    return garments[0].export_settled_particles()


def _remap_candidate_state(env, lane, state):
    """Translate native semantic rigid keys to the resident lane's pool names."""
    bodies, robots, cameras = state
    names = {}
    scene = env.scene_manager
    for record in scene.layout_manager.get_layout_records(lane, "Rigid"):
        obj = scene._rigid_and_dynamic_objects[lane][record["inst_name"]]
        label = record.get("label")
        key = ((label, record["category_idx"]) if label is not None else
               (None, "Clutter" if record.get("type") == "cluttered" else "Rigid",
                obj.model_name, record["category_idx"]))
        if key in names:
            raise ValueError(f"Ambiguous native rigid identity {key}")
        names[key] = record["inst_name"]
    if set(names) != set(bodies):
        raise ValueError("Native candidate and resident rigid inventories differ")
    return {names[key]: value for key, value in bodies.items()}, robots, cameras


def _layout_rngs(config, n_envs):
    seed = config.get("layout_rng_seed")
    if seed is None:
        return [random.Random() for _ in range(n_envs)]
    offset = config.get("layout_rng_lane_offset", 0)
    if type(seed) is not int or seed < 0 or type(offset) is not int or offset < 0:
        raise ValueError("layout_rng_seed and layout_rng_lane_offset must be nonnegative integers")
    return [random.Random(int.from_bytes(hashlib.sha256(
        f"robodojo-layout-v1:{seed}:{offset + lane}".encode("ascii")).digest(), "big"))
        for lane in range(n_envs)]


def _export_state(env, lane):
    origin = _as_numpy(env.env_origins[lane])
    bodies = {}
    for name, obj in _active_rigid_bodies(env.scene_manager, lane).items():
        pos, rot = obj.get_world_pose()
        bodies[name] = (
            _as_numpy(pos) - origin,
            _as_numpy(rot),
            _as_numpy(obj.get_linear_velocity()),
            _as_numpy(obj.get_angular_velocity()),
        )

    robots = []
    for actor in env.robot_manager.robot_key:
        view = actor.root_physx_view
        pose = _as_numpy(view.get_root_transforms()[lane])
        # IsaacLab's root state uses a wxyz link pose and world-frame COM velocity.
        root = np.concatenate((
            pose[:3] - origin,
            pose[[6, 3, 4, 5]],
            _as_numpy(view.get_root_velocities()[lane]),
        ))
        robots.append((
            root,
            _as_numpy(view.get_dof_positions()[lane]),
            _as_numpy(view.get_dof_velocities()[lane]),
            _as_numpy(view.get_dof_position_targets()[lane]),
            _as_numpy(view.get_dof_velocity_targets()[lane]),
            _as_numpy(view.get_dof_actuation_forces()[lane]),
        ))

    cameras = [
        tuple(_as_numpy(v) for v in xform.get_local_pose())
        for xform in env.camera_manager.cameras_xform[lane]
    ]
    groups = (*bodies.values(), *robots, *cameras)
    if not all(np.isfinite(value).all() for group in groups for value in group):
        raise ValueError("Reset candidate contains non-finite simulator state")
    return bodies, robots, cameras


def _candidate_worker(connection, config, layouts, seeds, gpu, prestarted_app=None):
    native = None
    try:
        from robodojo_runtime.arena_exec_audit import verify_exec_allocator
        from robodojo_runtime.settled_cloth import native_candidate_config
        verify_exec_allocator("candidate")
        # This process owns only the candidate and has sent its result before
        # Kit's fast shutdown exits the process.
        with phase("candidate.native_init"):
            cloth_candidate = config.get("shared_world_settled_cloth", False)
            if cloth_candidate and (len(seeds) != 1 or len(layouts) != 1 or prestarted_app is not None):
                raise ValueError("Settled cloth needs one native candidate lane without a prestarted shared app")
            extra = {"prestarted_app": prestarted_app} if prestarted_app is not None else {}
            if cloth_candidate:
                extra["candidate_nonblocking_close"] = True
            if config.get("shared_world_candidate_state_only", False) and not cloth_candidate:
                extra["state_only_candidate"] = True
            candidate_config = native_candidate_config(config) if cloth_candidate else config
            native = NativeEnv(candidate_config, n_envs=len(seeds), fast_shutdown=True, gpu=gpu, **extra)
        with phase("candidate.settle"):
            _reset_validated(native.env, layouts, seeds)
        with phase("candidate.export"):
            if cloth_candidate:
                # Match the native first-observation boundary before recording
                # particles. Rendering alone must not be treated as settling.
                native.get_native_obs()
                key = _settled_cloth_key(native.env, config, layouts[0], seeds[0])
                states = [(_export_state(native.env, 0), native.env.obs_manager.instruction[0],
                           _capture_settled_cloth(native.env, 0), key)]
            else:
                states = [
                    (_export_state(native.env, lane), native.env.obs_manager.instruction[lane])
                    for lane in range(len(seeds))
                ]
        connection.send(("ok", states))
    except _CandidateUnstable as error:
        connection.send(("unstable", {"lanes": error.lanes, "detail": str(error)}))
    except CandidateCameraTimeout:
        connection.send(("camera_timeout", traceback.format_exc()))
    except Exception:
        connection.send(("error", traceback.format_exc()))
    finally:
        connection.close()
        if native is not None:
            native.close(False)


def _start_candidate(sock, worker, parent_pid):
    with sock:
        _guard_parent_death(parent_pid)
        connection = FramedSocket(sock)
        try:
            args = connection.recv()
        except EOFError:
            return
        worker(connection, *args)


def _prepare_candidate(config, layouts, seeds, gpu, *, deadline=None, prestarted=None):
    """Settle the requested episodes in a disposable stage before touching peers."""
    if deadline is None:
        deadline = time.monotonic() + shared_timeouts(config)["candidate"]
    for attempt in range(2):
        if time.monotonic() >= deadline:
            if prestarted is not None:
                prestarted.close()
            raise TimeoutError("Timed out preparing RoboDojo reset candidate")
        try:
            outcome = prestarted.run(layouts, seeds, deadline) if prestarted is not None else None
        except Exception as error:
            raise _CandidateCleanupError("Prestarted candidate request or cleanup failed") from error
        prestarted = None
        status, result = outcome if outcome is not None else _prepare_candidate_once(config, layouts, seeds, gpu, deadline)
        if status == "ok":
            return result
        if status == "camera_timeout" and attempt == 0:
            continue
        if status == "camera_timeout":
            raise CandidateCameraTimeout(result)
        if status == "error":
            raise RuntimeError(result)
        if status == "unstable":
            raise _CandidateUnstable(result["lanes"], result["detail"])
        raise RuntimeError(f"Unknown reset candidate status: {status!r}")


def _prepare_settled_cloth(world, layouts, seeds, deadline):
    candidates = []
    layout_keyed = _settled_cloth_cache_by_layout(world.task_config)
    for index, (layout, seed) in enumerate(zip(layouts, seeds, strict=True)):
        effective_seed = 0 if layout_keyed else seed
        key = _settled_cloth_key(world.env, world.task_config, layout, effective_seed)
        candidate = world._settled_cloth_cache.get(key)
        if candidate is None:
            try:
                result = _prepare_candidate(world.task_config, [layout], [effective_seed], world._gpu, deadline=deadline)
            except _CandidateUnstable as error:
                if error.lanes != (0,):
                    raise RuntimeError("Invalid one-lane cloth candidate stability result") from error
                raise _CandidateUnstable([index], str(error)) from error
            if len(result) != 1 or len(result[0]) != 4 or result[0][3] != key:
                raise RuntimeError("Native settled-cloth candidate identity differs")
            candidate = result[0]
            world._settled_cloth_cache.put(key, candidate)
        if len(candidate) != 4 or candidate[3] != key:
            raise RuntimeError("Cached native settled-cloth identity differs")
        candidates.append(candidate)
    return candidates


@traced("candidate.lifecycle")
def _prepare_candidate_once(config, layouts, seeds, gpu, deadline):
    """Run and reap one candidate before returning any status to the caller."""
    global _candidate_processes_started
    context = multiprocessing.get_context("spawn")
    parent, child = socket.socketpair()
    with parent, child:
        process = context.Process(
            target=_start_candidate, args=(child, _candidate_worker, os.getpid())
        )
        process.start()
        _candidate_processes_started += 1
        child.close()
        received = False
        pidfd = None
        status = None
        try:
            pidfd = open_pidfd(process.pid)
            connection = FramedSocket(parent)
            connection.send((config, layouts, seeds, gpu), deadline)
            status, result = connection.recv(deadline)
            received = True
            return status, result
        except TimeoutError as error:
            raise TimeoutError("Timed out preparing RoboDojo reset candidate") from error
        except (EOFError, OSError) as error:
            raise RuntimeError("RoboDojo reset candidate exited without a snapshot") from error
        finally:
            parent.close()
            candidate_pid = process.pid
            reaped = False
            try:
                exitcode, forced = finish_candidate(
                    process, pidfd, received=received,
                    close_timeout=shared_timeouts(config)["candidate_close"], status=status,
                )
                reaped = True
                logger.warning("RoboDojo reset candidate pid=%s received=%s status=%s exitcode=%s signal=%s forced_cleanup=%s",
                               candidate_pid, received, status, exitcode,
                               -exitcode if exitcode is not None and exitcode < 0 else None, forced)
                if received and (forced or exitcode != 0):
                    raise RuntimeError(
                        f"Candidate did not close normally (exit={exitcode}, forced={forced})"
                    )
            except Exception as error:
                if not reaped:
                    logger.warning("RoboDojo reset candidate pid=%s cleanup failed; final exitcode/signal unavailable: %s",
                                   candidate_pid, error)
                detail = f"; original candidate failure:\n{result}" if status in ("error", "camera_timeout", "unstable") else ""
                raise _CandidateCleanupError(
                    f"Could not safely clean up RoboDojo reset candidate{detail}"
                ) from error


def _direct_lane_state(env, lane, seed):
    """Build the initial state from the active layout and X5 articulation defaults."""
    bodies = {}
    for key, obj in _active_rigid_bodies(env.scene_manager, lane).items():
        rotation = np.asarray(obj.default_ori, dtype=np.float32)
        bodies[key] = (
            np.asarray(obj.default_pos, dtype=np.float32), rotation / np.linalg.norm(rotation),
            np.asarray(obj._default_linear_velocity, dtype=np.float32),
            np.asarray(obj._default_angular_velocity, dtype=np.float32),
        )
    robots = []
    for actor in env.robot_manager.robot_key:
        data = actor.data
        root = _as_numpy(data.default_root_state[lane])
        root[3:7] /= np.linalg.norm(root[3:7])
        positions = _as_numpy(data.default_joint_pos[lane])
        velocities = _as_numpy(data.default_joint_vel[lane])
        robots.append((root, positions, velocities, positions, velocities, np.zeros_like(velocities)))

    # Use the native camera randomization and instruction sampler with isolated
    # generators. Re-seeding Kit/Torch in this process would also affect peers.
    env.camera_manager.init_camera_pose(env_ids=[lane], local_rng=np.random.RandomState(seed))
    cameras = [
        tuple(_as_numpy(value) for value in xform.get_local_pose())
        for xform in env.camera_manager.cameras_xform[lane]
    ]
    instruction = env.obs_manager.sample_lane_instruction(lane, seed)
    return (bodies, robots, cameras), instruction


def _restore_state(env, lane, state):
    import torch

    bodies, robots, cameras = state
    scene = env.scene_manager
    objects = _active_rigid_bodies(scene, lane)
    if set(bodies) != set(objects):
        raise RuntimeError(f"Reset candidate rigid bodies differ from shared lane {lane}")
    origin = _as_numpy(env.env_origins[lane])
    for name, (pos, rot, linear, angular) in bodies.items():
        obj = objects[name]
        obj.set_world_pose(position=pos + origin, orientation=rot)
        obj.set_linear_velocity(torch.as_tensor(linear))
        obj.set_angular_velocity(torch.as_tensor(angular))

    for actor, values in zip(env.robot_manager.robot_key, robots, strict=True):
        root, pos, vel, pos_target, vel_target, effort_target = (
            torch.as_tensor(value, device=actor.device).unsqueeze(0) for value in values
        )
        root = root.clone()
        root[:, :3] += env.env_origins[lane]
        ids = torch.tensor([lane], device=actor.device)
        actor.reset(ids)
        actor.write_root_state_to_sim(root, env_ids=ids)
        actor.write_joint_state_to_sim(pos, vel, env_ids=ids)
        actor.set_joint_position_target(pos_target, env_ids=ids)
        actor.set_joint_velocity_target(vel_target, env_ids=ids)
        actor.set_joint_effort_target(effort_target, env_ids=ids)

        # X5's implicit actuators pass these targets directly to PhysX.
        # Apply only this row now so the backend is restored before the first
        # control frame without flushing peer actuator buffers or stepping.
        view = actor.root_physx_view
        view.set_dof_position_targets(actor.data.joint_pos_target, ids)
        view.set_dof_velocity_targets(actor.data.joint_vel_target, ids)
        view.set_dof_actuation_forces(actor.data.joint_effort_target, ids)

    manager = env.camera_manager
    for xform, (pos, rot) in zip(manager.cameras_xform[lane], cameras, strict=True):
        xform.set_local_pose(pos, rot)


def _verify_state(env, lane, expected):
    current_bodies, current_robots, current_cameras = _export_state(env, lane)
    bodies, robots, cameras = expected
    pairs = [(f"body {name}", current_bodies[name], target) for name, target in bodies.items()]
    for kind, current, reference in (("robot", current_robots, robots), ("camera", current_cameras, cameras)):
        pairs.extend(
            (f"{kind} {i}", values, target)
            for i, (values, target) in enumerate(zip(current, reference, strict=True))
        )
    for name, current, reference in pairs:
        for component, (actual, target) in enumerate(zip(current, reference, strict=True)):
            if component == 0 and name.startswith("robot"):
                target = target.copy()
                if np.dot(actual[3:7], target[3:7]) < 0:
                    target[3:7] *= -1
            elif component == 1 and not name.startswith("robot") and np.dot(actual, target) < 0:
                target = -target
            if not np.allclose(actual, target, atol=1e-5, rtol=0):
                delta = float(np.max(np.abs(actual - target)))
                raise RuntimeError(
                    f"Shared lane {lane} diverged from reset candidate for {name} "
                    f"component {component} (max abs difference {delta})"
                )


def _publish_reset_transforms(env, lanes):
    """Make restored body poses visible to mounted cameras without a physics tick."""
    sim = env.sim.sim
    if hasattr(getattr(env, "scene_manager", None), "shared_layouts"):
        # Flush lane-local scene/particle placement even when a layout has no rigid bodies.
        from omni.physx import get_physx_simulation_interface
        get_physx_simulation_interface().flush_changes()
        env.scene_manager.shared_layouts.reset_dynamic_bodies(lanes)
    if env.use_fabric:
        sim.forward()
    else:
        # IsaacLab forward() only publishes Fabric. CPU PhysX cameras and
        # the renderer read the articulated poses from USD.
        sim.physics_sim_view.update_articulations_kinematic()
        env.physics_interface.update_transformations(False, True)
        # The articulation update leaves restored rigid and articulation USD
        # xforms at their previous/parking locations when no physics tick runs.
        _publish_selected_rigid_to_usd(env, lanes)
        _publish_selected_articulations_to_usd(env, lanes)
        bindings = getattr(getattr(env, "scene_manager", None), "shared_layouts", None)
        if bindings is not None:
            bindings.publish_garment_frames(lanes)


def _publish_selected_rigid_to_usd(env, lanes):
    """Publish selected PhysX poses without changing their velocities or ticking physics."""
    from isaacsim.core.prims import XFormPrim
    from omni.physx import get_physx_simulation_interface

    restored = []
    for lane in lanes:
        for body in _active_rigid_bodies(env.scene_manager, lane).values():
            view = body._rigid_prim_view
            position, orientation = view.get_world_poses()
            position, orientation = position.clone(), orientation.clone()
            linear = body.get_linear_velocity().clone()
            angular = body.get_angular_velocity().clone()
            XFormPrim.set_world_poses(view, positions=position, orientations=orientation, usd=True)
            # USD pose authoring can clear PhysX velocities, even with no tick.
            body.set_linear_velocity(linear)
            body.set_angular_velocity(angular)
            restored.append((body, position, orientation, linear, angular))

    if restored:
        # Drain USD edits now. Otherwise a later PhysX update can overwrite
        # a pose or velocity written after reset returned.
        get_physx_simulation_interface().flush_changes()
        for body, position, orientation, linear, angular in restored:
            body.set_world_pose(position=position[0], orientation=orientation[0])
            body.set_linear_velocity(linear)
            body.set_angular_velocity(angular)


def _publish_selected_articulations_to_usd(env, lanes):
    """Publish active articulation root and link FK poses to USD without ticking physics."""
    scene = getattr(env, "scene_manager", None)
    art_by_lane = getattr(scene, "_articulation_objects", None)
    if not art_by_lane:
        return
    active = [
        obj
        for lane in lanes
        if lane < len(art_by_lane)
        for obj in art_by_lane[lane].values()
    ]
    if not active:
        return

    from isaacsim.core.prims import XFormPrim
    from omni.physx import get_physx_simulation_interface
    import torch
    from robodojo_runtime.articulation_drives import read_drives, restore_drives

    restored = []
    for obj in active:
        view = obj._articulation_view
        physics_view = view._physics_view
        root_pos, root_ori = view.get_world_poses()
        root_pos, root_ori = root_pos.clone(), root_ori.clone()
        lin_vel = obj.get_linear_velocity().clone()
        ang_vel = obj.get_angular_velocity().clone()
        joint_pos = obj.get_joint_positions().clone()
        joint_vel = obj.get_joint_velocities().clone()
        drives = read_drives(physics_view)
        link_paths = list(physics_view.link_paths[0])
        link_transforms = _as_numpy(physics_view.get_link_transforms())[0]

        if getattr(obj, "usd_prim_path", None) not in link_paths:
            XFormPrim.set_world_poses(view, positions=root_pos, orientations=root_ori, usd=True)
        for link_path, tf in sorted(
            zip(link_paths, link_transforms, strict=True),
            key=lambda item: item[0].count("/"),
        ):
            pos = torch.as_tensor(tf[:3], dtype=root_pos.dtype, device=root_pos.device).reshape(1, 3)
            wxyz = torch.as_tensor(tf[[6, 3, 4, 5]], dtype=root_ori.dtype, device=root_ori.device).reshape(1, 4)
            XFormPrim(prim_paths_expr=link_path).set_world_poses(positions=pos, orientations=wxyz, usd=True)
        restored.append((obj, view, physics_view, root_pos, root_ori, lin_vel, ang_vel, joint_pos, joint_vel, drives))

    get_physx_simulation_interface().flush_changes()
    for obj, view, physics_view, root_pos, root_ori, lin_vel, ang_vel, joint_pos, joint_vel, drives in restored:
        view.set_world_poses(positions=root_pos, orientations=root_ori)
        obj.set_linear_velocity(lin_vel)
        obj.set_angular_velocity(ang_vel)
        obj.set_joint_positions(joint_pos)
        obj.set_joint_velocities(joint_vel)
        restore_drives(physics_view, drives)


class _CameraFrameBarrier:
    """Track the first post-change scene update and each selected product's frame."""

    def __init__(self, paths):
        self.paths = set(paths)
        self.target = None
        self.seen = {}

    def pre_update(self, frame):
        if self.target is None:
            self.target = int(frame)

    def rendered(self, path, frame):
        if path in self.paths:
            self.seen[path] = int(frame)

    def ready(self):
        return self.target is not None and all(
            self.seen.get(path, -1) >= self.target for path in self.paths
        )


@contextmanager
def _observe_product_frames(paths, *, immediate=False):
    """Observe the renderer's frame numbers for the requested render products."""
    import carb.eventdispatcher
    import omni.kit.app
    import omni.usd
    from omni.syntheticdata import _syntheticdata

    barrier = _CameraFrameBarrier(paths)

    def pre_update(event):
        barrier.pre_update(event["SWHFrameNumber"] or event["frameNumber"])

    interface = _syntheticdata.acquire_syntheticdata_interface()

    def rendered(event):
        payload = event.payload
        path = str(interface.parse_rendered_simulation_event(
            payload["product_path_handle"], payload["results"]
        )[0])
        barrier.rendered(path, payload["swh_frame_number"])

    pre_subscription = carb.eventdispatcher.get_eventdispatcher().observe_event(
        event_name=omni.kit.app.GLOBAL_EVENT_PRE_UPDATE,
        on_event=pre_update, observer_name="robodojo-camera-swh-barrier",
    )
    stream = omni.usd.get_context().get_rendering_event_stream()
    # The synchronized path reads immediately after one Replicator step, before another Kit update
    # could pop queued legacy notifications. Observe new frames at push time on this path.
    subscribe = stream.create_subscription_to_push_by_type if immediate else stream.create_subscription_to_pop_by_type
    render_subscription = subscribe(int(omni.usd.StageRenderingEventType.NEW_FRAME), rendered,
                                    name="robodojo-camera-swh-barrier")
    try:
        yield barrier
    finally:
        pre_subscription = None
        render_subscription = None


def _render_camera_products(env, lanes):
    """Wait until each selected product renders the first scene update after this call."""
    manager = env.capture_manager
    paths = {manager._camera_views[cam][lane]._render_product_path
             for cam in range(manager.num_cams) for lane in lanes}
    with _observe_product_frames(paths) as barrier:
        started = time.monotonic()
        for _ in range(30):
            env.render()
            if barrier.ready():
                return
            if time.monotonic() - started > 30:
                break
        raise TimeoutError("Timed out waiting for selected RoboDojo camera products")


def _validate_layouts(layouts, existing_fixtures):
    for layout in layouts:
        if set(layout) != {"Rigid", *_FIXTURE_KEYS} or not layout["Table"].get("static", True):
            raise ValueError("Shared reset requires rigid bottles and static fixtures")
        bottles = layout["Rigid"].get("bottle", [])
        labels = {bottle["label"] for bottle in bottles}
        models = {bottle["category_idx"] for bottle in bottles}
        if (set(layout["Rigid"]) != {"bottle"} or len(bottles) != 4
                or labels != {"bottle0", "bottle1", "bottle2", "bottle3"}
                or len(models) != 4 or not models <= _BOTTLE_MODELS):
            raise ValueError("A shared layout must contain four distinct catalog bottles")
        fixtures = {key: layout[key] for key in _FIXTURE_KEYS}
        if existing_fixtures is None:
            existing_fixtures = fixtures
        if fixtures != existing_fixtures:
            raise ValueError("Shared reset requires unchanged static fixtures and background")
    return existing_fixtures


def _prepare_shared_catalog(env, fixtures):
    """Validate the full fixed pool before touching the live World or candidate."""
    inventory = [env.seed_manager.get_seed_scene_info(index) for index in env.seed_manager.seed_info]
    _validate_layouts(inventory, fixtures)
    env.scene_manager.validate_shared_rigid_layouts([0] * len(inventory), inventory)
    representatives = {}
    signatures = {}
    for layout in inventory:
        for record in layout["Rigid"]["bottle"]:
            model = record["category_idx"]
            signature = tuple(deepcopy(record.get(key)) for key in ("type", "scale", "physics", "visual"))
            if model in signatures and signatures[model] != signature:
                raise ValueError(f"Shared bottle model {model} has inconsistent catalog properties")
            signatures[model] = signature
            representatives.setdefault(model, record)
    if set(representatives) != _BOTTLE_MODELS:
        raise ValueError("Shared bottle catalog is incomplete")
    return representatives


def _validate_pickup_layouts(layouts, fixtures):
    for layout in layouts:
        if set(layout) != {"Rigid", *_FIXTURE_KEYS} or not layout["Table"].get("static", True):
            raise ValueError("Shared pickup requires rigid objects and static fixtures")
        seen = set()
        targets = 0
        for category, records in layout["Rigid"].items():
            for record in records:
                key = ("Clutter" if record.get("type") == "cluttered" else "Rigid",
                       category, record["category_idx"])
                if key in seen:
                    raise ValueError(f"Duplicate shared pickup object {key}")
                seen.add(key)
                targets += record.get("label") == "target"
        if targets != 1:
            raise ValueError("Shared pickup requires exactly one target")
        current = {key: layout[key] for key in _FIXTURE_KEYS}
        if fixtures is None:
            fixtures = current
        if current != fixtures:
            raise ValueError("Shared reset requires unchanged static fixtures and background")
    return fixtures


def _prepare_pickup_catalog(env, fixtures):
    inventory = [env.seed_manager.get_seed_scene_info(index) for index in env.seed_manager.seed_info]
    _validate_pickup_layouts(inventory, fixtures)
    env.scene_manager.validate_shared_rigid_layouts([0] * len(inventory), inventory)
    representatives, signatures = {}, {}
    for layout in inventory:
        for category, records in layout["Rigid"].items():
            for record in records:
                key = ("Clutter" if record.get("type") == "cluttered" else "Rigid",
                       category, record["category_idx"])
                signature = tuple(deepcopy(record.get(k)) for k in ("type", "scale", "physics", "visual"))
                if key in signatures and signatures[key] != signature:
                    raise ValueError(f"Shared object {key} has inconsistent catalog properties")
                signatures[key] = signature
                representatives.setdefault(key, record)
    return representatives


def _settled_cloth_enabled(config):
    reset_mode = config.get("shared_world_reset_mode", "candidate")
    fold = config.get("task_name") in ("fold_clothes", "fold_clothes_random")
    default = bool(fold and reset_mode == "reset_dr_fast")
    value = config.get("shared_world_settled_cloth", default)
    if type(value) is not bool:
        raise ValueError("shared_world_settled_cloth must be boolean")
    return value


def _pause_parked_articulation_gravity_enabled(config):
    reset_mode = config.get("shared_world_reset_mode", "candidate")
    default = reset_mode == "reset_dr_fast"
    value = config.get("shared_world_pause_parked_articulation_gravity", default)
    if type(value) is not bool or (value and reset_mode != "reset_dr_fast"):
        raise ValueError("Parked articulation gravity suspension requires direct reset and a boolean flag")
    return value


class SharedWorld(NativeEnv):
    """Batch one control frame at a time and latch terminal lane observations."""

    def __init__(self, config, n_envs, *, fast_shutdown=False, startup_rpc_closed=None):
        if threading.current_thread() is not threading.main_thread():
            raise RuntimeError("Isaac shared world must run on the main thread")
        if not config.get("headless", True):
            raise ValueError("shared_world requires headless mode because idle shapes remain visible to scene queries")
        enabled = config.get("shared_world_prestart_candidate", False)
        reset_mode = config.get("shared_world_reset_mode", "candidate")
        if reset_mode not in ("candidate", "reset_dr_fast"):
            raise ValueError(f"Unknown shared_world_reset_mode {reset_mode!r}")
        settled_cloth = _settled_cloth_enabled(config)
        fold = config.get("task_name") in ("fold_clothes", "fold_clothes_random")
        if fold and reset_mode == "reset_dr_fast" and not settled_cloth:
            raise ValueError("Fold fast reset requires an identity-bound native settled-cloth candidate")
        if settled_cloth and (not fold or reset_mode != "reset_dr_fast" or enabled):
            raise ValueError("Settled cloth requires a fold task and direct reset without candidate prestart")
        diag = config.get("shared_world_cloth_diagnostic_mode", False)
        if type(diag) is not bool:
            raise ValueError("shared_world_cloth_diagnostic_mode must be boolean")
        _settled_cloth_cache_by_layout(config)
        _pause_parked_articulation_gravity_enabled(config)
        if config.get("env_cfg_type", "arx_x5") != "arx_x5":
            raise ValueError("shared_world requires the arx_x5 environment configuration")
        if reset_mode == "reset_dr_fast" and enabled:
            raise ValueError("Direct reset cannot prestart a candidate")
        if reset_mode == "candidate" and config["task_name"] not in ("put_bottles_into_dustbin", "general_pickup"):
            raise ValueError("This task requires shared_world_reset_mode=reset_dr_fast")
        if type(enabled) is not bool:
            raise ValueError("shared_world_prestart_candidate must be boolean")
        if type(config.get("shared_world_candidate_state_only", False)) is not bool:
            raise ValueError("shared_world_candidate_state_only must be boolean")
        _pooled_geometry(config)
        _warm_reset_extra_captures(config)
        _step_extra_captures(config)
        startup_options = {} if startup_rpc_closed is None else {"startup_rpc_closed": startup_rpc_closed}
        super().__init__(
            config,
            n_envs=n_envs,
            fast_shutdown=fast_shutdown,
            per_camera_render_products=_shared_world_camera_mode(config) == "per_camera",
            **startup_options,
        )
        self._per_camera = _shared_world_camera_mode(config) == "per_camera"
        # RTX may report a ready image before cold-start materials finish rendering.
        # Warm only the first tiled capture; never advance the physics clock.
        self._cold_tiled_capture_pending = not self._per_camera
        self._warm_reset_pending = set()
        self._terminated = [False] * n_envs
        self._truncated = [False] * n_envs
        self._last_obs = [None] * n_envs
        self._initialized = [False] * n_envs
        self._usable = True
        self._layout_rngs = _layout_rngs(config, n_envs)
        self._episode_metadata = [None] * n_envs
        if reset_mode == "candidate" and config["task_name"] == "general_pickup":
            self.env.scene_manager._shared_include_clutter = True
        self._fixtures = None
        self._prestart_enabled = enabled
        self._prestarted_candidate = None
        self._cold_pool_audit = None
        if settled_cloth:
            from robodojo_runtime.settled_cloth import SnapshotCache
            self._settled_cloth_cache = SnapshotCache(
                config.get("shared_world_cloth_cache_entries", 16),
                cache_dir=config.get("shared_world_cloth_cache_dir"),
            )

    def world_topology(self):
        """Report the actual Isaac process and scene size to the stage owner."""
        info = {"pid": os.getpid(), "lanes": int(self.env.num_envs),
                "capture_extra_reads": _step_extra_captures(self.task_config),
                "prestart_candidate": self.task_config.get("shared_world_prestart_candidate", False),
                "candidate_state_only": self.task_config.get("shared_world_candidate_state_only", False),
                "capture_mode": self.task_config.get("shared_world_capture_mode", "render"),
                "pooled_geometry": _pooled_geometry(self.task_config),
                "malloc_arena_max": os.environ.get("MALLOC_ARENA_MAX")}
        if _settled_cloth_enabled(self.task_config):
            info["settled_cloth"] = "native_candidate_verified"
            cache = getattr(self, "_settled_cloth_cache", None)
            if cache is not None:
                info["settled_cloth_cache_stats"] = dict(cache.stats)
        if self.task_config.get("shared_world_keep_articulations_awake", False) and getattr(self.env, "sim", None):
            attrs = self.env.articulation_sleep_attributes
            if not attrs or any(attr.Get() != 0 for attr in attrs):
                raise RuntimeError("A shared World articulation sleep threshold changed")
            from omni.physx import get_physx_simulation_interface
            import omni.usd
            stage_id = omni.usd.get_context().get_stage_id()
            interface = get_physx_simulation_interface()
            if not hasattr(self, "_articulation_sleep_links") and self.task_config.get("shared_world_reset_mode") == "reset_dr_fast":
                from .articulation_drives import native_articulation_links
                self._articulation_sleep_links = native_articulation_links(self.env)
            info["articulation_sleep_samples"] = {
                path: {"link": link, "is_sleeping": interface.is_sleeping(stage_id, key)}
                for path, (link, key) in getattr(self, "_articulation_sleep_links", {}).items()
            }
            info["articulation_sleep_thresholds"] = [
                {"path": str(attr.GetPrimPath()), "original": old, "current": attr.Get()}
                for attr, old in attrs.items()
            ]
            info["physx_dynamics_override"] = self.env.physics_interface.get_overwrite_gpu_setting()
        if self.task_config.get("shared_world_rigid_cpu_dynamics", False) and getattr(self.env, "sim", None) is not None:
            override = self.env.physics_interface.get_overwrite_gpu_setting()
            if override != 0:
                raise RuntimeError("PhysX CPU rigid dynamics override changed")
            info["physx_dynamics_override"] = override
        if "physx_dynamics_override" not in info and getattr(self.env, "sim", None) is not None:
            physics = getattr(self.env, "physics_interface", None)
            read_override = getattr(physics, "get_overwrite_gpu_setting", None)
            if callable(read_override):
                info["physx_dynamics_override"] = read_override()
        if getattr(self, "_zero_delay_settings", None):
            info.update(capture_mode="zero_delay", **self._zero_delay_settings)
        if self.task_config.get("task_name"):
            info.update(task_name=self.task_config["task_name"], native_step_limit=int(self.env.step_lim))
            seed_manager = getattr(self.env, "seed_manager", None)
            if seed_manager is not None and hasattr(seed_manager, "eval_seed"):
                info["eval_seed"] = seed_manager.eval_seed
            if self.task_config.get("shared_world_pool_audit", False) and all(self._initialized):
                if self._cold_pool_audit is None:
                    from .pool_audit import read_native_pool
                    self._cold_pool_audit = read_native_pool(self)
                info["pool_audit"] = self._cold_pool_audit
        if self.task_config.get("shared_world_reset_mode") == "reset_dr_fast":
            info.update(reset_mode="reset_dr_fast", candidate_processes=_candidate_processes_started)
            if getattr(self.env, "sim", None) is not None and any(self._initialized):
                info.update(physics_tick=int(self.env.sim.sim.current_time_step_index),
                            lane_action_counts=[int(n) for n in self.env.take_action_cnt],
                            lane_episodes=deepcopy(self._episode_metadata))
                bindings = getattr(getattr(self.env, "scene_manager", None), "shared_layouts", None)
                if bindings is not None:
                    info["dynamic_child_bodies"] = bindings.dynamic_child_states()
                    if _pause_parked_articulation_gravity_enabled(self.task_config):
                        info["articulation_gravity_states"] = bindings.articulation_gravity_states()
                        info["articulation_gravity_schema_additions"] = deepcopy(bindings.gravity_schema_additions)
                    if os.environ.get("ROBODOJO_WORLD_TOPOLOGY_AUDIT") == "1":
                        from .topology_audit import lane_state
                        info["lane_state_audit"] = [lane_state(self, lane) for lane in range(self.env.num_envs)]
                        info["last_reset_audit"] = deepcopy(self._last_reset_audit)
        return [info]

    def _require_usable(self):
        if self._closed or not self._usable:
            raise RuntimeError("RoboDojo shared world is closed or needs to be recreated after a failed reset or step")

    def _require_initialized(self):
        self._require_usable()
        if not all(self._initialized):
            raise RuntimeError("Reset every RoboDojo lane before requesting vector observations or stepping")

    @traced("world.reset")
    def reset(self, lanes, seeds):
        self._require_usable()
        if not lanes:
            return
        env = self.env
        warm_lanes = {lane for lane in lanes if self._initialized[lane]}
        pending_rngs = {}
        if self.random:
            inventory_size = len(env.seed_manager.seed_info)
            for lane in lanes:
                pending_rngs[lane] = random.Random()
                pending_rngs[lane].setstate(self._layout_rngs[lane].getstate())
            layout_ids = [pending_rngs[lane].randrange(inventory_size) for lane in lanes]
            seeds = [pending_rngs[lane].randrange(1_000_000_000) for lane in lanes]
        else:
            layout_ids = seeds
        settled_cloth = _settled_cloth_enabled(self.task_config)
        deadline = (time.monotonic() + shared_timeouts(self.task_config)["candidate"]
                    if self.random or settled_cloth else None)
        cloth_candidates = None
        for attempt in range(_RANDOM_STABILITY_ATTEMPTS if self.random else 1):
            layouts = [env.seed_manager.get_seed_scene_info(index) for index in layout_ids]
            direct = self.task_config.get("shared_world_reset_mode") == "reset_dr_fast"
            if direct:
                if env.sim is None:
                    self._catalog = SavedLayoutPool(env.seed_manager.get_seed_scene_info(index)
                                                    for index in env.seed_manager.seed_info)
                    if self.task_config.get("shared_world_rigid_cpu_dynamics", False):
                        self._catalog.require_rigid_dynamics()
                for layout in layouts:
                    self._catalog.validate(layout)
                states, fixtures = None, None
            else:
                pickup = self.task_config.get("task_name") == "general_pickup"
                fixtures = (_validate_pickup_layouts if pickup else _validate_layouts)(layouts, self._fixtures)
                env.scene_manager.validate_shared_rigid_layouts(lanes, layouts)
                if env.sim is None:
                    self._catalog = (_prepare_pickup_catalog if pickup else _prepare_shared_catalog)(env, fixtures)
            try:
                if direct:
                    if settled_cloth:
                        cloth_candidates = _prepare_settled_cloth(self, layouts, seeds, deadline)
                    break
                prestarted, self._prestarted_candidate = getattr(self, "_prestarted_candidate", None), None
                if self.random:
                    kwargs = {"deadline": deadline}
                    if prestarted is not None:
                        kwargs["prestarted"] = prestarted
                    states = _prepare_candidate(self.task_config, layouts, seeds, self._gpu, **kwargs)
                else:
                    kwargs = {"prestarted": prestarted} if prestarted is not None else {}
                    states = _prepare_candidate(self.task_config, layouts, seeds, self._gpu, **kwargs)
                break
            except _CandidateCleanupError:
                self._usable = False
                raise
            except _CandidateUnstable as error:
                if not self.random:
                    raise
                failed = error.lanes
                if not failed or len(set(failed)) != len(failed) or any(
                    not isinstance(i, int) or i < 0 or i >= len(lanes) for i in failed
                ):
                    raise RuntimeError(f"Invalid unstable candidate lane indices: {failed}") from error
                logger.warning(
                    "Unstable random candidate attempt %d/%d: candidate_lanes=%s world_lanes=%s layout_ids=%s sim_seeds=%s",
                    attempt + 1, _RANDOM_STABILITY_ATTEMPTS, list(failed),
                    [lanes[i] for i in failed], list(layout_ids), list(seeds),
                )
                if attempt + 1 == _RANDOM_STABILITY_ATTEMPTS:
                    raise RandomSceneUnstableExhausted(
                        f"Random scene remains unstable after {_RANDOM_STABILITY_ATTEMPTS} attempts; "
                        f"candidate lanes {list(failed)}, world lanes {[lanes[i] for i in failed]}"
                    ) from None
                for i in failed:
                    rng = pending_rngs[lanes[i]]
                    layout_ids[i] = rng.randrange(inventory_size)
                    seeds[i] = rng.randrange(1_000_000_000)
        audit = states is None and os.environ.get("ROBODOJO_WORLD_TOPOLOGY_AUDIT") == "1"
        if audit:
            from .topology_audit import finish_reset, global_rng_state, lane_state
            global_before = global_rng_state() if env.sim is not None else None
            peer_audit = {i: lane_state(self, i) for i in range(env.num_envs)
                          if i not in lanes and self._initialized[i]}
        self._usable = False
        if states is None:
            if cloth_candidates is None:
                self._apply_reset(lanes, layouts, seeds, states, layout_ids=layout_ids)
            else:
                self._apply_reset(lanes, layouts, seeds, states, layout_ids=layout_ids,
                                  cloth_candidates=cloth_candidates)
        else:
            self._apply_reset(lanes, layouts, seeds, states)
        for lane, rng in pending_rngs.items():
            self._layout_rngs[lane].setstate(rng.getstate())
        self._fixtures = fixtures
        for lane in lanes:
            self._initialized[lane] = True
            self._terminated[lane] = False
            self._truncated[lane] = False
            self._last_obs[lane] = None
        if not hasattr(self, "_episode_metadata"):
            self._episode_metadata = [None] * len(self._initialized)
        for lane, layout_id, seed in zip(lanes, layout_ids, seeds, strict=True):
            self._episode_metadata[lane] = {"layout_id": int(layout_id), "sim_seed": int(seed)}
        if audit:
            self._last_reset_audit = finish_reset(self, lanes, layouts, peer_audit, global_before)
        self._usable = True
        if (_warm_reset_extra_captures(self.task_config)
                or self.task_config.get("shared_world_capture_mode") == "zero_delay"):
            if not hasattr(self, "_warm_reset_pending"):
                self._warm_reset_pending = set()
            self._warm_reset_pending.update(warm_lanes)
        if getattr(self, "_prestart_enabled", False):
            try:
                from robodojo_runtime.candidate_prestart import PrestartedCandidate
                self._prestarted_candidate = PrestartedCandidate(self.task_config, self._gpu, env.num_envs)
            except Exception:
                logger.exception("Could not start optional candidate; next reset will use a fresh process")

    def close(self, clear_cache=True):
        standby, self._prestarted_candidate = getattr(self, "_prestarted_candidate", None), None
        try:
            if standby is not None:
                standby.close()
        finally:
            super().close(clear_cache)

    @traced("world.apply_reset")
    def _apply_reset(self, lanes, layouts, seeds, states, *, layout_ids=None, cloth_candidates=None):
        env = self.env
        scene = env.scene_manager
        direct = states is None
        check_tick = direct and env.sim is not None
        if check_tick:
            start_tick = int(env.sim.sim.current_time_step_index)
        peer_states = {}
        peer_scene_states = {}
        if check_tick and (cloth_candidates is not None or not getattr(self, "_direct_peers_checked", False)):
            peer_states = {lane: _export_state(env, lane) for lane in range(env.num_envs)
                           if lane not in lanes and self._initialized[lane]}
            peer_scene_states = {lane: scene.shared_layouts.snapshot(lane) for lane in peer_states}
        all_seeds = list(env.env_seeds)
        for lane, seed in zip(lanes, seeds):
            all_seeds[lane] = seed
        env._set_env_seeds_full(all_seeds)
        scene.update_env_seeds(all_seeds)
        env.robot_manager.update_env_seeds(all_seeds)
        env.camera_manager.update_env_seeds(all_seeds)
        if env.sim is None:
            # Every lane and model must exist before the first physics play.
            representatives = self._catalog
            if direct:
                from env.scene_manager.shared_layout import SharedLayoutBindings
                scene.shared_layouts = SharedLayoutBindings(
                    scene, self._catalog,
                    pause_parked_articulation_gravity=_pause_parked_articulation_gravity_enabled(self.task_config))
            pickup = self.task_config.get("task_name") == "general_pickup"
            for lane in range(env.num_envs):
                if direct:
                    scene.layout_manager.set_saved_layout(lane, self._catalog.cold_layout(layouts[0]))
                    continue
                pooled = deepcopy(layouts[0])
                if pickup:
                    pooled["Rigid"] = {}
                    for index, ((kind, category, model), record) in enumerate(sorted(representatives.items())):
                        record = deepcopy(record)
                        record["label"] = f"pool{index}"
                        record["default_pos"] = [0., 0., 1000. + index * 10.]
                        pooled["Rigid"].setdefault(category, []).append(record)
                    scene.layout_manager.set_saved_layout(lane, pooled)
                    continue
                rows = []
                for model, record in sorted(representatives.items()):
                    record = deepcopy(record)
                    record["label"] = f"pool{model}"
                    record["default_pos"] = [0., 0., 1000. + model * 10.]
                    rows.append(record)
                pooled["Rigid"]["bottle"] = rows
                scene.layout_manager.set_saved_layout(lane, pooled)
            scene._shared_preallocate = True
            scene._shared_pooled_geometry = _pooled_geometry(self.task_config)
            if not direct:
                scene._shared_pool_size = len(representatives)
            record_process_memory("startup.before_launch_sim")
            with phase("startup.launch_sim"):
                env.launch_sim(env.config)
            aa_mode = self.task_config.get("shared_world_zero_delay_aa_mode")
            if aa_mode is not None:
                self._zero_delay_settings.update(zero_delay.verify_aa_mode(aa_mode))
            record_process_memory("startup.after_launch_sim")
            if env.sim.sim.cfg.enable_scene_query_support:
                raise RuntimeError("shared_world requires scene query support to be disabled")
            if direct:
                scene.shared_layouts.initialize()
            else:
                scene.initialize_shared_pool()
            record_process_memory("startup.after_initialize_pool")
            env.robot_manager.reset()
            env.capture_manager.reset()
            scene.setup_scene = False

        if direct:
            scene.shared_layouts.reload(lanes, layouts)
        else:
            scene.reload_selected_rigid(lanes, layouts)
        if direct:
            with phase("world.direct_state_build"):
                if cloth_candidates is None:
                    states = [_direct_lane_state(env, lane, seed)
                              for lane, seed in zip(lanes, seeds, strict=True)]
                elif _settled_cloth_cache_by_layout(self.task_config):
                    states = []
                    for lane, candidate, seed in zip(lanes, cloth_candidates, seeds, strict=True):
                        bodies, robots, _ = _remap_candidate_state(env, lane, candidate[0])
                        env.camera_manager.init_camera_pose(env_ids=[lane], local_rng=np.random.RandomState(seed))
                        cameras = [
                            tuple(_as_numpy(value) for value in xform.get_local_pose())
                            for xform in env.camera_manager.cameras_xform[lane]
                        ]
                        instruction = env.obs_manager.sample_lane_instruction(lane, seed)
                        states.append(((bodies, robots, cameras), instruction))
                else:
                    states = [(_remap_candidate_state(env, lane, candidate[0]), candidate[1])
                              for lane, candidate in zip(lanes, cloth_candidates, strict=True)]
        for lane, (state, instruction), seed in zip(lanes, states, seeds, strict=True):
            _restore_state(env, lane, state)
            env.obs_manager.instruction[lane] = instruction
            env.obs_manager.desc_manager.instruction[lane] = [instruction]
            env.traj_recorder.reset_env(lane)
            env.current_env_seed_map[lane] = seed
            env.success[lane] = True
            env.end_flag[lane] = False
            env.take_action_cnt[lane] = 0
        if cloth_candidates is not None:
            for lane, candidate in zip(lanes, cloth_candidates, strict=True):
                scene.shared_layouts.install_settled_cloth(lane, candidate[2])
        _publish_reset_transforms(env, lanes)
        if direct:
            scene.shared_layouts.verify_saved_poses(lanes)
        for lane, (state, _) in zip(lanes, states, strict=True):
            _verify_state(env, lane, state)
        env.robot_manager.control_manager.reset_selected(lanes)
        env.robot_manager.set_origin_endpose(lanes)
        env.robot_manager.set_robot_init_state(lanes)
        if direct:
            env.reset_task_lanes(lanes, layout_ids)
        else:
            reward_manager = env.reward_manager
            reward_manager.reset_selected(lanes)
            reward_manager.init_state(lanes)
            with reward_manager.registration_lanes(lanes):
                env.run_reward()
                if hasattr(env, "get_score"):
                    env.get_score()
        if check_tick and int(env.sim.sim.current_time_step_index) != start_tick:
            raise RuntimeError("Direct reset advanced the resident World's physics clock")
        if peer_states:
            for peer, expected in peer_states.items():
                _verify_state(env, peer, expected)
                current = scene.shared_layouts.snapshot(peer)
                before = peer_scene_states[peer]
                if current.keys() != before.keys() or any(
                    not np.allclose(current[key], value, atol=1e-5, rtol=0) for key, value in before.items()
                ):
                    raise RuntimeError(f"Direct reset changed native scene state in untouched lane {peer}")
            self._direct_peers_checked = True
            logger.info("Direct reset verified %d untouched peer lanes at physics tick %d", len(peer_states), start_tick)

    @traced("world.capture")
    def _capture(self, lanes):
        if not lanes:
            return

        env = self.env
        # A nonempty buffer does not guarantee that cold RTX materials have
        # converged. 64 successful reads are a bounded warmup measured on the
        # supported scene, not a generic material-readiness guarantee.
        config = getattr(self, "task_config", {})
        pending = getattr(self, "_warm_reset_pending", set())
        # Rendering is world-wide. Until the reset lanes have been returned,
        # a peer-only capture must also skip the potentially stale first read.
        if config.get("shared_world_capture_mode") == "zero_delay":
            deadline = time.monotonic() + camera_timeout(config)
            if getattr(self, "_rpc_deadline", None) is not None:
                # The initialization deadline is an absolute owner-enforced
                # cutoff. Do not consume a second of a potentially short total
                # budget merely to reserve time for the reply.
                reserve = 0.0 if getattr(self, "_rpc_initialization_limited", False) else 1.0
                deadline = min(deadline, self._rpc_deadline - reserve)
            cold = self._cold_tiled_capture_pending
            warm = bool(pending) and not cold
            capture_kwargs = {}
            if warm:
                warm_sf = zero_delay.warm_reset_rt_subframes(config)
                if warm_sf != 1:
                    capture_kwargs["rt_subframes"] = warm_sf
                explicit_flush = config.get("shared_world_zero_delay_warm_reset_flush_dlaa")
                if explicit_flush is None:
                    fluids = getattr(getattr(env, "scene_manager", None), "_fluid_objects", ())
                    flush_dlaa = any(bool(lane_fluids) for lane_fluids in fluids)
                else:
                    flush_dlaa = bool(explicit_flush)
                if flush_dlaa:
                    capture_kwargs["flush_dlaa"] = True
            guard = getattr(self, "_watch_cold_capture", nullcontext) if cold else nullcontext
            with guard(deadline):
                raw = zero_delay.capture_once(
                    env, lanes, cold=cold, deadline=deadline,
                    directory=config.get("save_dir", "."), observe_products=_observe_product_frames,
                    **capture_kwargs,
                )
            self._store_capture(lanes, raw, pending)
            return
        from env.camera_manager.capture.camera_view import CameraNotReady

        warm = bool(pending)
        warm_extra = _warm_reset_extra_captures(config) if warm else 0
        extra = max(_step_extra_captures(config), warm_extra)
        reads = 64 if getattr(self, "_cold_tiled_capture_pending", False) else 1 + extra
        timeout = camera_timeout(config)
        rpc_deadline = getattr(self, "_rpc_deadline", None)
        for read_index in range(reads):
            started = time.monotonic()
            deadline = started + timeout
            if rpc_deadline is not None:
                # Both processes use the same host's monotonic clock. Reserve
                # time to return a structured failure before the RPC expires.
                deadline = min(deadline, rpc_deadline - 1.0)
            if read_index == 0 and reads > 1:
                logger.info("RoboDojo camera warmup lanes=%s frames=%d per_frame_budget_s=%.3f rpc_limited=%s",
                            lanes, reads, max(0.0, deadline - started),
                            rpc_deadline is not None and deadline < started + timeout)
            for attempt in range(_CAMERA_READY_ATTEMPTS):
                if time.monotonic() >= deadline:
                    raise RuntimeError(f"Camera was not ready after {attempt} renders: readiness or RPC deadline exceeded")
                with phase("camera.render"):
                    if getattr(self, "_per_camera", False):
                        _render_camera_products(env, lanes)
                    else:
                        env.render()
                try:
                    with phase("camera.get_obs"):
                        raw = env.obs_manager.get_obs(env_idx_list=lanes)
                except CameraNotReady as error:
                    logger.warning("RoboDojo camera not ready lanes=%s frame=%d/%d attempt=%d elapsed_s=%.3f budget_s=%.3f rpc_limited=%s: %s",
                                   lanes, read_index + 1, reads, attempt + 1, time.monotonic() - started,
                                   max(0.0, deadline - started), rpc_deadline is not None and deadline < started + timeout, error)
                    if attempt + 1 == _CAMERA_READY_ATTEMPTS or time.monotonic() >= deadline:
                        raise RuntimeError(f"Camera was not ready after {attempt + 1} renders: {error}") from error
                else:
                    if time.monotonic() >= deadline:
                        raise RuntimeError(f"Camera was not ready after {attempt + 1} renders: readiness or RPC deadline exceeded")
                    if attempt:
                        logger.warning("RoboDojo camera ready lanes=%s frame=%d/%d attempts=%d elapsed_s=%.3f",
                                       lanes, read_index + 1, reads, attempt + 1, time.monotonic() - started)
                    break
        self._store_capture(lanes, raw, pending)

    def _store_capture(self, lanes, raw, pending):
        self._cold_tiled_capture_pending = False
        for lane in lanes:
            self._last_obs[lane] = _training_observation(deepcopy(raw[lane]), raw[lane]["instruction"])
        pending.difference_update(lanes)

    def get_obs(self):
        self._require_initialized()
        self._capture([
            lane for lane in range(self.env.num_envs)
            if self._last_obs[lane] is None or not (self._terminated[lane] or self._truncated[lane])
        ])
        return list(self._last_obs)

    def step(self, actions):
        self._require_initialized()
        try:
            return self._step(actions)
        except BaseException:
            # A failed control, reward or terminal capture may follow a
            # committed physics step. Replaying the chunk would advance it twice.
            self._usable = False
            raise

    @traced("world.step")
    def _step(self, actions):
        env = self.env
        rewards = [0.0] * env.num_envs
        executed = [0] * env.num_envs
        limit = min(env.step_lim, self.task_config.get("max_episode_steps", env.step_lim))
        split_points = np.cumsum(self.action_dims)[:-1]
        for frame in actions.swapaxes(0, 1):
            active = []
            exhausted = []
            for lane in range(env.num_envs):
                if self._terminated[lane] or self._truncated[lane]:
                    continue
                if env.take_action_cnt[lane] >= env.step_lim or env.end_flag[lane]:
                    self._truncated[lane] = True
                    exhausted.append(lane)
                else:
                    active.append(lane)
            self._capture(exhausted)
            if not active:
                break
            with phase("world.build_controls"):
                controls = [
                    _control_info_from_action(env, dict(zip(JOINT_KEYS, np.split(frame[lane], split_points))), "joint")
                    for lane in active
                ]
            for lane in active:
                env.take_action_cnt[lane] += 1
            from robodojo_runtime.toast_cuda700_trace import record as trace_toast_frame
            trace_toast_frame(env, 'frame_before')
            with phase("world.apply_targets"):
                env.apply_targets(controls, active)
            trace_toast_frame(env, 'frame_after')
            with phase("world.reward_queries"):
                frame_rewards = env.reward_manager.get_reward(final_check=True, env_idx_list=active)
                # NativeEnv's success query also evaluates final checks.
                successes = env.reward_manager.get_reward(final_check=True, env_idx_list=active)
            terminal = []
            for lane in active:
                executed[lane] += 1
                rewards[lane] += float(frame_rewards[lane])
                self._terminated[lane] = bool(successes[lane] > 1 - 1e-3)
                self._truncated[lane] = bool(env.take_action_cnt[lane] >= limit or env.end_flag[lane])
                if self._terminated[lane] or self._truncated[lane]:
                    terminal.append(lane)
            self._capture(terminal)
        obs = self.get_obs()
        return [
            (obs[i], rewards[i], self._terminated[i], self._truncated[i],
             {"success": self._terminated[i], "executed_steps": executed[i],
              **(getattr(self, "_episode_metadata", [None] * env.num_envs)[i] or {})})
            for i in range(env.num_envs)
        ]
