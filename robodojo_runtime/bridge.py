# Copyright 2026 The RPent Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Lazy simulator bridge for RLinf and RPent.

Each native scene is owned by one process. Isolated slots use spawned workers
when there is more than one slot. In shared mode each world hosts one or more
lanes in its own worker. No simulator modules are imported at module load.
"""

from __future__ import annotations

import argparse
import logging
import multiprocessing
import os
import random
import signal
import sys
import threading
import time
import traceback
from concurrent.futures import FIRST_EXCEPTION, ThreadPoolExecutor, wait
from copy import deepcopy
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np

from robodojo_runtime import assets_root, source_root
from robodojo_runtime.managed_assets import validate_managed_asset_profiles
from robodojo_runtime.failure import failure_category, record_failure
from robodojo_runtime.gpu_binding import GPUIdentity, bind_shared_gpu
from robodojo_runtime import zero_delay

logger = logging.getLogger(__name__)


def _validate_eval_seed(value):
    """Dataset layout-directory seed, separate from per-lane simulation RNGs."""
    if type(value) is not int or value < 0:
        raise ValueError("task_config.eval_seed must be a nonnegative integer")
    return value


def _native_benchmark_stream(config, n_envs):
    """Validate and create the opt-in single-lane paired benchmark RNG."""
    enabled = config.get("native_benchmark_episode_stream", False)
    if type(enabled) is not bool:
        raise ValueError("native_benchmark_episode_stream must be a boolean")
    articulation_rebind = config.get("native_benchmark_articulation_rebind", False)
    if type(articulation_rebind) is not bool or (articulation_rebind and (
            not enabled or n_envs != 1 or config.get("task_name") != "fill_egg_holder")):
        raise ValueError("native_benchmark_articulation_rebind requires the isolated fill_egg_holder benchmark")
    button_rebind = config.get("native_benchmark_button_rebind", False)
    if type(button_rebind) is not bool or (button_rebind and (
            not enabled or n_envs != 1 or config.get("task_name") != "press_by_number" or articulation_rebind)):
        raise ValueError("native_benchmark_button_rebind requires the isolated press_by_number benchmark")
    laptop_rebind = config.get("native_benchmark_laptop_rebind", False)
    if type(laptop_rebind) is not bool or (laptop_rebind and (
            not enabled or n_envs != 1 or config.get("task_name") != "store_laptop_and_headphones"
            or articulation_rebind or button_rebind)):
        raise ValueError("native_benchmark_laptop_rebind requires the isolated standard laptop benchmark")
    if "native_benchmark_articulation_readback" in config and (
            type(config["native_benchmark_articulation_readback"]) is not bool or not articulation_rebind):
        raise ValueError("native_benchmark_articulation_readback requires holder rebind and a boolean")
    laptop_readback = config.get("native_benchmark_laptop_readback", True)
    if type(laptop_readback) is not bool or ("native_benchmark_laptop_readback" in config and not laptop_rebind):
        raise ValueError("native_benchmark_laptop_readback requires the laptop benchmark")
    button_readback = config.get("native_benchmark_button_readback", True)
    if type(button_readback) is not bool or ("native_benchmark_button_readback" in config and not button_rebind):
        raise ValueError("native_benchmark_button_readback requires the button benchmark")
    fast_close = config.get("native_benchmark_fast_close", False)
    if type(fast_close) is not bool or (fast_close and not enabled):
        raise ValueError("native_benchmark_fast_close requires native_benchmark_episode_stream and a boolean")
    if not enabled:
        if "native_benchmark_stability_attempts" in config:
            raise ValueError("native_benchmark_stability_attempts requires native_benchmark_episode_stream")
        return None
    if config.get("shared_world", False) is not False or n_envs != 1:
        raise ValueError("native_benchmark_episode_stream requires one isolated lane")
    if config.get("random") is not True:
        raise ValueError("native_benchmark_episode_stream requires random=True")
    if config.get("shared_world_capture_mode", "render") != "render":
        raise ValueError("native_benchmark_episode_stream requires render capture")
    if config.get("layout_rng_seed") is None:
        raise ValueError("native_benchmark_episode_stream requires layout_rng_seed")
    _native_benchmark_attempt_limit(config)
    # Reuse the shared implementation to avoid drift in seed derivation.
    from robodojo_runtime.shared_world import _layout_rngs

    return _layout_rngs(config, 1)[0]


def _native_benchmark_attempt_limit(config):
    """Keep the experimental retry bound explicit and no larger than RLinf's eight."""
    attempts = config.get("native_benchmark_stability_attempts", 1)
    if type(attempts) is not int or not 1 <= attempts <= 8:
        raise ValueError("native_benchmark_stability_attempts must be an integer between 1 and 8")
    return attempts


def _native_benchmark_unstable(error):
    """Only the source's own unchained stability exception is retryable."""
    if (type(error).__name__ != "UnStableError" or error.__cause__ is not None
            or error.__context__ is not None):
        return False
    try:
        from utils.cluttered_generator import UnStableError
    except ImportError:
        return False
    return type(error) is UnStableError


JOINT_KEYS = (
    "left_arm_joint_state",
    "right_arm_joint_state",
    "left_ee_joint_state",
    "right_ee_joint_state",
)
DEFAULT_ACTION_DIMS = (6, 6, 1, 1)


def _shared_world_camera_mode(task_config: dict) -> str:
    mode = task_config.get("shared_world_camera_mode", "tiled")
    if not isinstance(mode, str) or mode not in ("tiled", "per_camera"):
        raise ValueError("shared_world_camera_mode must be 'tiled' or 'per_camera'")
    if mode == "per_camera" and task_config.get("shared_world") is not True:
        raise ValueError("shared_world_camera_mode='per_camera' requires shared_world=True")
    return mode


def _random_reset(env) -> None:
    """Choose a saved template and a fresh simulation seed for each reset."""
    index = random.randrange(len(env.seed_manager.seed_info))
    template = env.seed_manager.get_seed_scene_info(index)
    file_id = env.seed_manager.get_layout_file_id(index)
    env._episode_layout_ids = dict.fromkeys(range(env.num_envs), file_id)
    fresh = [random.randrange(0, 1_000_000_000) for _ in range(env.num_envs)]
    _reset_layouts(env, [template] * env.num_envs, fresh)


def _reset_layouts(env, layouts, seeds, *, retry_candidate_camera=False) -> None:
    """Run the normal task reset with explicit layouts and simulation seeds."""
    env.traj_recorder.reset_all()
    env.env_seeds = seeds
    env.success = [True] * env.num_envs
    env.end_flag = [False] * env.num_envs
    env.take_action_cnt = [0] * env.num_envs
    env.current_env_seed_map = dict(enumerate(seeds))
    for idx, layout in enumerate(layouts):
        env.scene_manager.layout_manager.set_saved_layout(idx, layout)
    # Bypass CollectEnv.reset (it would overwrite the template via
    # get_seed_scene_info(env_seed)); call the task-class reset directly.
    from robodojo_runtime.perf_trace import phase
    with phase("candidate.task_reset"):
        for cls in type(env).__mro__[1:]:
            if "reset" in cls.__dict__:
                cls.reset(env, seed=seeds)
                break
    env.obs_manager.reset()
    with phase("candidate.setup_scene"):
        if retry_candidate_camera:
            env.setup_scene(retry_candidate_camera=True)
        else:
            env.setup_scene()
    env.robot_manager.set_origin_endpose()
    env.robot_manager.set_robot_init_state()
    env.reward_manager.init_state()
    env.run_reward()
    if hasattr(env, "get_score"):
        try:
            env.get_score()
        except Exception as exc:  # noqa: BLE001
            logger.warning("get_score registration failed: %s", exc)


def _standard_reset(env, layout: int) -> None:
    env.reset(seed=layout)
    if hasattr(env, "get_score"):
        try:
            env.get_score()
        except Exception as exc:  # noqa: BLE001
            logger.warning("get_score registration failed: %s", exc)


def _control_info_from_action(env, action: dict, action_type: str) -> dict:
    """Convert a policy action dict to control_info (mirrors eval_env.take_action_batch)."""
    control_info: dict[str, Any] = {}
    for robot in env.robot_manager.robot_list:
        if robot.type != "target":
            continue
        name = robot.arm_name.split("_")[0]
        if action_type == "joint":
            key_name = env.robot_manager.process_name(robot.arm_name)
            control_info[key_name] = {"position": list(action[key_name])}
            gripper_key = env.robot_manager.process_name(robot.gripper_name)
            if robot.ee_type == "gripper":
                val = float(np.clip(action[gripper_key][0], 0, 1))
                if robot.gripper_move["sign"] == 1:
                    val = (
                        val * (robot.gripper_scale[1] - robot.gripper_scale[0])
                        + robot.gripper_scale[0]
                    )
                else:
                    val = (1 - val) * (
                        robot.gripper_scale[1] - robot.gripper_scale[0]
                    ) + robot.gripper_scale[0]
                vals = [
                    val,
                    val * robot.gripper_move["mimic"][1] + robot.gripper_move["mimic"][2],
                ]
                control_info[gripper_key] = {"position": vals}
        elif action_type == "ee":
            key_name = f"{name}_ee_pose"
            obs_name = env.robot_manager.process_name(robot.arm_name)
            target_pose = action[key_name]
            ik_result = env.robot_manager.solve_ik(target_pose=target_pose, env_idx=0, robot=robot)
            if ik_result["status"] == "Success":
                control_info[obs_name] = {"position": ik_result["joint_value"]}
            # Gripper must be controlled in ee mode too (mirror
            # eval_env.take_action_batch); otherwise set_gripper / move_to's
            # gripper arg are silently ignored.
            gripper_key = env.robot_manager.process_name(robot.gripper_name)
            if robot.ee_type == "gripper" and gripper_key in action:
                val = float(np.clip(action[gripper_key][0], 0, 1))
                if robot.gripper_move["sign"] == 1:
                    val = (
                        val * (robot.gripper_scale[1] - robot.gripper_scale[0])
                        + robot.gripper_scale[0]
                    )
                else:
                    val = (1 - val) * (
                        robot.gripper_scale[1] - robot.gripper_scale[0]
                    ) + robot.gripper_scale[0]
                vals = [
                    val,
                    val * robot.gripper_move["mimic"][1] + robot.gripper_move["mimic"][2],
                ]
                control_info[gripper_key] = {"position": vals}
    return control_info


def _build_env_cfg(args: Any) -> Any:
    from env.global_configs import BENCHMARK, ENV_CONFIG_PATH, ROOT_DIR
    from omegaconf import OmegaConf
    from utils.load_file import load_yaml
    from utils.pipeline_utils import (
        process_config,
        process_randomization,
        resolve_random_task_num_envs,
    )

    task_registry = __import__(f"task.{BENCHMARK}.task_registry", fromlist=["task_config_path"])
    collect_cfg = load_yaml(os.path.join(ENV_CONFIG_PATH, args.env_cfg_type + ".yml"))
    collect_cfg["seed"] = _validate_eval_seed(getattr(args, "eval_seed", 0))
    vision_cfg = collect_cfg.setdefault("observation", {}).setdefault("vision", {})
    vision_cfg["depth"] = True
    vision_cfg["intrinsic_matrix"] = True
    vision_cfg["extrinsic_matrix"] = True
    collect_cfg["task_name"] = args.task
    collect_cfg["num_envs"] = args.num_envs
    collect_cfg["device_id"] = args.cuda_device
    collect_cfg["save_dir"] = args.save_dir
    camera_cfg = load_yaml(
        os.path.join(ENV_CONFIG_PATH, "camera", collect_cfg["config"]["camera"] + ".yml")
    )
    camera_cfg = OmegaConf.merge(
        camera_cfg,
        OmegaConf.create(
            {
                "annotator": {
                    "common": {
                        "distance_to_image_plane_capture": {
                            "type": "distance_to_image_plane",
                            "device": "cpu",
                        }
                    },
                    "cam_head": {
                        "distance_to_image_plane_capture": {
                            "type": "distance_to_image_plane",
                            "device": "cpu",
                        }
                    },
                    "cam_left_wrist": {
                        "distance_to_image_plane_capture": {
                            "type": "distance_to_image_plane",
                            "device": "cpu",
                        }
                    },
                    "cam_right_wrist": {
                        "distance_to_image_plane_capture": {
                            "type": "distance_to_image_plane",
                            "device": "cpu",
                        }
                    },
                }
            }
        ),
    )
    env_cfg = OmegaConf.create(
        {
            "sim": load_yaml(
                os.path.join(
                    ENV_CONFIG_PATH,
                    "sim",
                    collect_cfg["config"]["sim"] + ".yml",
                )
            ),
            "scene": load_yaml(
                os.path.join(
                    ENV_CONFIG_PATH,
                    "scene",
                    collect_cfg["config"]["scene"] + ".yml",
                )
            ),
            "camera": camera_cfg,
            "robot": load_yaml(
                os.path.join(
                    ENV_CONFIG_PATH,
                    "robot",
                    collect_cfg["config"]["robot"] + ".yml",
                )
            ),
            "task_env": load_yaml(
                task_registry.task_config_path(
                    os.path.join(ROOT_DIR, "task", BENCHMARK, "config"),
                    args.task,
                )
            ),
            "collect_cfg": collect_cfg,
            "eval_cfg": collect_cfg,
        }
    )
    capped = (args.num_envs if getattr(args, "direct_shared_reset", False)
              else resolve_random_task_num_envs(args.task, args.num_envs, env_cfg.sim))
    OmegaConf.update(env_cfg, "sim.scene.num_envs", capped, force_add=True)
    OmegaConf.update(env_cfg, "collect_cfg.num_envs", capped, force_add=True)
    env_cfg = process_randomization(env_cfg)
    env_cfg, _ = process_config(env_cfg, task_name=args.task)
    OmegaConf.update(
        env_cfg,
        "camera.default_frequency",
        collect_cfg["observation"].get("collect_freq", 0),
        force_add=True,
    )
    env_cfg.sim.seed = [0 for _ in range(capped)]
    aa_mode = getattr(args, "shared_world_zero_delay_aa_mode", None)
    if aa_mode is not None:
        OmegaConf.update(env_cfg, "sim.render.antialiasing_mode", aa_mode, force_add=True)
    return env_cfg


def validate_action(action: dict, action_type: str, action_dims=DEFAULT_ACTION_DIMS) -> dict:
    """Validate a native joint or end-pose target before executing any motion."""
    keys = (
        JOINT_KEYS
        if action_type == "joint"
        else ("left_ee_pose", "right_ee_pose", "left_ee_joint_state", "right_ee_joint_state")
    )
    widths = action_dims if action_type == "joint" else (7, 7, 1, 1)
    if action_type not in ("joint", "ee"):
        raise ValueError("action_type must be joint or ee")
    result = {}
    for key, width in zip(keys, widths):
        if action_type == "ee" and key.endswith("_ee_joint_state") and key not in action:
            continue
        value = np.asarray(action[key], dtype=np.float64)
        if value.shape != (width,) or not np.isfinite(value).all():
            raise ValueError(f"{key} must contain {width} finite values")
        result[key] = value
    return result


def _training_observation(native, instruction):
    if (
        not isinstance(instruction, str)
        or not instruction.strip()
        or "<" in instruction
        or ">" in instruction
    ):
        raise ValueError("RoboDojo instruction is empty or contains unresolved template markers")
    obs = {
        "state": np.concatenate(
            [np.asarray(native["state"][key]).reshape(-1) for key in JOINT_KEYS]
        ).astype(np.float32),
        "instruction": instruction,
        "vision": native["vision"],
    }
    for camera, key in (
        ("cam_head", "full_image"),
        ("cam_left_wrist", "left_wrist_image"),
        ("cam_right_wrist", "right_wrist_image"),
    ):
        color = native["vision"].get(camera, {}).get("color")
        if color is not None:
            obs[key] = np.asarray(color, dtype=np.uint8)
    if "full_image" not in obs:
        raise ValueError("RoboDojo observation requires cam_head.color")
    return obs


def _check_asset_profiles(task_config):
    # Without an explicit asset root NativeEnv loads Assets/ from the selected
    # source tree. Match that resolution before changing process state.
    root = os.environ.get("ROBODOJO_ASSETS_ROOT") or task_config.get("source_root") or assets_root()
    validate_managed_asset_profiles(Path(root).expanduser().resolve(), task_config)


class NativeEnv:
    """Own one steppable scene and its Isaac application on the main thread."""

    def __init__(
        self,
        task_config: dict,
        *,
        n_envs: int = 1,
        fast_shutdown: bool = False,
        gpu: GPUIdentity | None = None,
        per_camera_render_products: bool = False,
        prestarted_app=None,
        state_only_candidate: bool = False,
        candidate_nonblocking_close: bool = False,
        startup_rpc_closed=None,
    ):
        if type(candidate_nonblocking_close) is not bool or (candidate_nonblocking_close and not fast_shutdown):
            raise ValueError("Candidate nonblocking close requires fast_shutdown")
        self._closed = False
        self._candidate_nonblocking_close = candidate_nonblocking_close
        self.env = None
        self.app = None
        self._mdl_cache_aliases = None
        self.task_config = task_config
        sync_capture = zero_delay.enabled(task_config)
        self._native_benchmark_rng = _native_benchmark_stream(task_config, n_envs)
        self._native_benchmark_usable = True
        self._native_benchmark_episode = None
        self._native_benchmark_episode_count = 0
        self._native_benchmark_attempts = []
        eval_seed = _validate_eval_seed(task_config.get("eval_seed", 0))
        self.action_dims = tuple(task_config.get("action_dims", DEFAULT_ACTION_DIMS))
        if len(self.action_dims) != 4 or any(
            not isinstance(d, (int, np.integer)) or d <= 0 for d in self.action_dims
        ):
            raise ValueError("action_dims must contain four positive integer widths")
        root = (
            Path(task_config["source_root"]).expanduser().resolve()
            if task_config.get("source_root")
            else source_root()
        )
        _check_asset_profiles(task_config)
        os.environ["ROBODOJO_SOURCE_ROOT"] = str(root)
        os.environ["ROBODOJO_ROOT"] = str(root)
        os.environ["ROBODOJO_ASSETS_ROOT"] = str(assets_root())
        sys.path.insert(0, str(root))
        self.random = bool(task_config.get("random", False))
        self._terminated = False
        self._truncated = False
        self._last_obs = None
        shared = task_config.get("shared_world", False)
        cpu_dynamics = task_config.get("shared_world_rigid_cpu_dynamics", False)
        if type(cpu_dynamics) is not bool:
            raise ValueError("shared_world_rigid_cpu_dynamics requires a boolean")
        if cpu_dynamics and not (shared and task_config.get("shared_world_reset_mode") == "reset_dr_fast"):
            raise ValueError("CPU rigid dynamics requires a shared World with a complete saved-layout pool")
        device = task_config.get("device", "cuda:0")
        cuda_device = task_config.get("cuda_device", 0)
        if shared:
            if device not in {"cuda", "cuda:0", "cpu"} or cuda_device != 0:
                raise ValueError("shared_world requires local CUDA device 0")
            self._gpu = bind_shared_gpu(gpu)

        from isaaclab.app import AppLauncher

        parser = argparse.ArgumentParser()
        AppLauncher.add_app_launcher_args(parser)
        args = parser.parse_args([])
        args.headless = task_config.get("headless", True)
        args.enable_cameras = True
        args.device = device
        args.kit_args = task_config.get("kit_args", "") + (
            " --enable isaacsim.replicator.behavior --enable isaacsim.sensors.camera"
        )
        args.direct_shared_reset = shared and task_config.get("shared_world_reset_mode") == "reset_dr_fast"
        args.task = task_config["task_name"]
        args.env_cfg_type = task_config.get("env_cfg_type", "arx_x5")
        args.eval_seed = eval_seed
        args.num_envs = n_envs
        args.cuda_device = cuda_device
        args.save_dir = task_config.get("save_dir", os.getcwd())
        if shared:
            args.kit_args += (
                " --/renderer/activeGpu=0 --/renderer/gpuEnumeration/glInterop/enabled=false"
            )
            args.multi_gpu = False
            args.fast_shutdown = fast_shutdown
        if sync_capture:
            args.kit_args += zero_delay.KIT_ARGS
        self.app = prestarted_app if prestarted_app is not None else AppLauncher(args).app
        try:
            if startup_rpc_closed is not None and startup_rpc_closed():
                # Only the app exists. AppLauncher's SIGTERM handler calls app.close()
                # too; escalation during this close must terminate, not reenter Kit.
                self._closed = True
                signal.signal(signal.SIGTERM, signal.SIG_DFL)
                if self.app.is_exiting():
                    raise RuntimeError("Kit was already exiting at the startup cancellation check")
                try:
                    self.app.close(wait_for_replicator=False)
                except Exception as error:
                    raise RuntimeError("Kit close after startup cancellation failed") from error
                raise EOFError("RoboDojo startup RPC closed during app launch")
            from robodojo_runtime.isaac_mdl_cache import install_mdl_cache
            self._mdl_cache_aliases = install_mdl_cache()
            if sync_capture:
                import omni.replicator.core as rep
                self._zero_delay_settings = zero_delay.verify_kit_settings()
                rep.orchestrator.set_capture_on_play(False)
            from robodojo_runtime.physx_cache_audit import record_physx_cache_settings
            record_physx_cache_settings()
            # The source tree imports Isaac modules, so import it only after launch.
            from src.collect_client.collect_env import create_collect_env

            args.shared_world_zero_delay_aa_mode = task_config.get("shared_world_zero_delay_aa_mode")
            config = _build_env_cfg(args)
            if shared and config.sim.get("device", "cpu") != "cpu":
                raise ValueError("shared_world requires RoboDojo CPU PhysX")
            if cpu_dynamics:
                config.sim.rigid_cpu_dynamics = True
            keep_awake = task_config.get("shared_world_keep_articulations_awake", False)
            if type(keep_awake) is not bool or (keep_awake and not shared):
                raise ValueError("shared_world_keep_articulations_awake requires a shared World and a boolean")
            if keep_awake:
                config.sim.keep_articulations_awake = True
            kwargs = {"shared_world": True} if shared else {}
            if state_only_candidate:
                kwargs["capture_images"] = False
            if per_camera_render_products:
                kwargs["per_camera_render_products"] = True
            if "mdl_export_overrides" in task_config:
                config.task_env.mdl_export_overrides = task_config["mdl_export_overrides"]
            if "rigid_mass_profiles" in task_config:
                config.task_env.rigid_mass_profiles = task_config["rigid_mass_profiles"]
            self.env = create_collect_env(config, self.app, **kwargs)
            if task_config.get("native_benchmark_articulation_rebind", False):
                self.env.scene_manager._native_benchmark_articulation_rebind = True
            if task_config.get("native_benchmark_button_rebind", False):
                self.env.scene_manager._native_benchmark_button_rebind = True
            if task_config.get("native_benchmark_laptop_rebind", False):
                self.env.scene_manager._native_benchmark_laptop_rebind = True
            if state_only_candidate and self.env.capture_manager is not None:
                raise ValueError("RoboDojo source created render products for a state-only candidate")
            if per_camera_render_products and not getattr(
                getattr(self.env, "capture_manager", None), "per_camera_render_products", False
            ):
                raise ValueError("RoboDojo source does not support per-camera render products")
            if self.env.num_envs != n_envs:
                raise ValueError(f"Task limits the scene to {self.env.num_envs} of {n_envs} lanes")
        except BaseException:
            if per_camera_render_products and fast_shutdown:
                logger.exception("Failed to start the RoboDojo per-camera scene")
            try:
                self.close(False)
            except Exception:
                logger.exception("Failed to close the partially constructed scene")
            raise

    def reset(self, seed: int | None = None) -> None:
        """Reset using an official layout or a random template and fresh seed."""
        if getattr(self, "_native_benchmark_rng", None) is not None:
            self._reset_benchmark_episode()
        elif self.random:
            _random_reset(self.env)
        else:
            _standard_reset(self.env, seed)
        self._terminated = False
        self._truncated = False
        self._last_obs = None

    def _reset_benchmark_episode(self):
        """Use an independent stream while retaining the native reset and settle check."""
        if not self._native_benchmark_usable:
            raise RuntimeError("Native benchmark scene is invalid after a failed reset; recreate it")
        env = self.env
        pending = random.Random()
        pending.setstate(self._native_benchmark_rng.getstate())
        self._native_benchmark_usable = False
        self._native_benchmark_episode = None
        self._native_benchmark_attempts = []
        self._native_benchmark_retry_snapshots = []
        limit = _native_benchmark_attempt_limit(self.task_config)
        for attempt_index in range(limit):
            start = time.monotonic()
            attempted = {"layout_id": None, "sim_seed": None, "layout_file_id": None}
            try:
                index = pending.randrange(len(env.seed_manager.seed_info))
                sim_seed = pending.randrange(1_000_000_000)
                attempted.update(layout_id=int(index), sim_seed=int(sim_seed))
                template = env.seed_manager.get_seed_scene_info(index)
                file_id = env.seed_manager.get_layout_file_id(index)
                attempted["layout_file_id"] = int(file_id)
                env._episode_layout_ids = {0: file_id}
                _reset_layouts(env, [template], [sim_seed])
            except Exception as error:
                retryable = limit > 1 and _native_benchmark_unstable(error)
                status = "rejected" if retryable else "error"
                self._native_benchmark_attempts.append({
                    **attempted, "status": status, "elapsed_seconds": time.monotonic() - start,
                    "error": f"{type(error).__name__}: {error}",
                })
                if retryable:
                    if ((self.task_config.get("native_benchmark_articulation_rebind", False)
                            and self.task_config.get("native_benchmark_articulation_readback", True))
                            or (self.task_config.get("native_benchmark_button_rebind", False)
                                and self.task_config.get("native_benchmark_button_readback", True))
                            or (self.task_config.get("native_benchmark_laptop_rebind", False)
                                and self.task_config.get("native_benchmark_laptop_readback", True))):
                        # Diagnostic-only readback after native stability rejects this draw.
                        # A readback failure must not change native retry behavior.
                        started = time.monotonic()
                        evidence = {**attempted, "snapshot": None, "error": None}
                        try:
                            if self.task_config.get("native_benchmark_button_rebind", False):
                                from robodojo_runtime.native_button_rebind import snapshot
                            elif self.task_config.get("native_benchmark_laptop_rebind", False):
                                from robodojo_runtime.native_laptop_rebind import snapshot
                            else:
                                from robodojo_runtime.native_articulation_rebind import snapshot
                            evidence["snapshot"] = snapshot(env)
                        except Exception as observation_error:
                            evidence["error"] = f"{type(observation_error).__name__}: {observation_error}"
                        evidence["observer_elapsed_seconds"] = time.monotonic() - started
                        self._native_benchmark_retry_snapshots.append(evidence)
                    # The benchmark owns this generator: every observed rejection
                    # consumes its draw just as every accepted attempt does.
                    self._native_benchmark_rng.setstate(pending.getstate())
                    if attempt_index + 1 < limit:
                        logger.warning("Native benchmark rejected unstable layout %s, sim seed %s (%s/%s)",
                                       index, sim_seed, attempt_index + 1, limit)
                        continue
                record_failure(error, phase="native_benchmark_reset", category=failure_category(error),
                               state_invalid=True, cleanup_status="required")
                error.robodojo_failure.update(attempted, native_reset_attempts=deepcopy(self._native_benchmark_attempts))
                raise
            self._native_benchmark_attempts.append({
                **attempted, "status": "accepted", "elapsed_seconds": time.monotonic() - start, "error": None,
            })
            self._native_benchmark_rng.setstate(pending.getstate())
            self._native_benchmark_episode = {
                **attempted, "episode_index": self._native_benchmark_episode_count
            }
            self._native_benchmark_episode_count += 1
            self._native_benchmark_usable = True
            return
        raise AssertionError("Native benchmark reset exhausted without an outcome")

    def world_topology(self):
        """Report the isolated scene only when paired benchmarking is enabled."""
        if getattr(self, "_native_benchmark_rng", None) is None:
            raise RuntimeError("world_topology requires shared_world=True")
        if not self._native_benchmark_usable:
            raise RuntimeError("Native benchmark scene is invalid after a failed reset; recreate it")
        env = self.env
        sim = getattr(env, "sim", None)
        tick = None if sim is None else int(sim.sim.current_time_step_index)
        info = {
            "pid": os.getpid(), "lanes": int(env.num_envs), "reset_mode": "native_task_reset",
            "capture_mode": "render", "task_name": self.task_config.get("task_name"),
            "native_step_limit": int(env.step_lim), "physics_tick": tick,
            "native_articulation_binding": ("store-existing-laptop-v1" if self.task_config.get(
                "native_benchmark_laptop_rebind", False) else "press-existing-buttons-v1" if self.task_config.get(
                "native_benchmark_button_rebind", False) else "fill-egg-existing-holder-v1" if self.task_config.get(
                "native_benchmark_articulation_rebind", False) else "native-default"),
            "native_teardown_policy": ("benchmark-fast-close-v1"
                                       if self.task_config.get("native_benchmark_fast_close", False)
                                       else "native-default"),
            "lane_action_counts": [int(n) for n in env.take_action_cnt],
            "lane_episodes": [deepcopy(self._native_benchmark_episode)],
            "native_reset_attempts": deepcopy(getattr(self, "_native_benchmark_attempts", [])),
        }
        if ((self.task_config.get("native_benchmark_articulation_rebind", False)
                and self.task_config.get("native_benchmark_articulation_readback", True))
                or (self.task_config.get("native_benchmark_button_rebind", False)
                    and self.task_config.get("native_benchmark_button_readback", True))
                or (self.task_config.get("native_benchmark_laptop_rebind", False)
                    and self.task_config.get("native_benchmark_laptop_readback", True))):
            if self.task_config.get("native_benchmark_button_rebind", False):
                from robodojo_runtime.native_button_rebind import snapshot
            elif self.task_config.get("native_benchmark_laptop_rebind", False):
                from robodojo_runtime.native_laptop_rebind import snapshot
            else:
                from robodojo_runtime.native_articulation_rebind import snapshot
            info["native_articulation_snapshot"] = snapshot(env)
            info["native_articulation_retry_snapshots"] = deepcopy(
                getattr(self, "_native_benchmark_retry_snapshots", []))
        seed_manager = getattr(env, "seed_manager", None)
        if seed_manager is not None and hasattr(seed_manager, "eval_seed"):
            info["eval_seed"] = seed_manager.eval_seed
        if seed_manager is not None and hasattr(seed_manager, "seed_info"):
            info["layout_inventory_size"] = len(seed_manager.seed_info)
        physics = getattr(env, "physics_interface", None)
        read_override = getattr(physics, "get_overwrite_gpu_setting", None)
        if callable(read_override):
            info["physx_dynamics_override"] = read_override()
        return [info]

    def get_native_obs(self) -> dict:
        """Return unflattened vision (including calibration), state and language."""
        if getattr(self, "_native_benchmark_rng", None) is not None and not self._native_benchmark_usable:
            raise RuntimeError("Native benchmark scene is invalid after a failed reset; recreate it")
        obs = self.env.get_obs(env_idx=0)
        instruction = self.env.obs_manager.desc_manager.get_one_description()[0]
        if (
            not isinstance(instruction, str)
            or not instruction.strip()
            or "<" in instruction
            or ">" in instruction
        ):
            raise ValueError(
                "RoboDojo instruction is empty or contains unresolved template markers"
            )
        obs["instruction"] = instruction
        return obs

    def get_obs(self) -> dict:
        """Return a training observation while retaining native camera metadata."""
        if getattr(self, "_native_benchmark_rng", None) is not None and not self._native_benchmark_usable:
            raise RuntimeError("Native benchmark scene is invalid after a failed reset; recreate it")
        if self._last_obs is not None and (self._terminated or self._truncated):
            return self._last_obs
        native = self.get_native_obs()
        self._last_obs = _training_observation(native, native["instruction"])
        return self._last_obs

    def apply_action(
        self, action: dict, action_type: str = "joint", *, eval_fair: bool = False
    ) -> None:
        """Apply a native target with the existing RPent control/count semantics."""
        if getattr(self, "_native_benchmark_rng", None) is not None and not self._native_benchmark_usable:
            raise RuntimeError("Native benchmark scene is invalid after a failed reset; recreate it")
        action = validate_action(action, action_type, self.action_dims)
        env = self.env
        if eval_fair and env.take_action_cnt[0] >= env.step_lim:
            raise RuntimeError("Episode step budget exhausted")
        control = _control_info_from_action(env, action, action_type)
        if eval_fair or (env.take_action_cnt[0] < env.step_lim and not env.end_flag[0]):
            env.take_action_cnt[0] += 1
        env.apply_target(control, 0)
        self._last_obs = None

    def step(self, actions: np.ndarray) -> tuple:
        """Execute a horizon and aggregate rewards; terminal slots remain latched."""
        if getattr(self, "_native_benchmark_rng", None) is not None and not self._native_benchmark_usable:
            raise RuntimeError("Native benchmark scene is invalid after a failed reset; recreate it")
        rewards = 0.0
        executed = 0
        for action in actions:
            if self._terminated or self._truncated:
                break
            if self.env.take_action_cnt[0] >= self.env.step_lim or self.env.end_flag[0]:
                self._truncated = True
                break
            split = np.split(action, np.cumsum(self.action_dims)[:-1])
            self.apply_action(dict(zip(JOINT_KEYS, split)))
            executed += 1
            rewards += float(self.env.reward_manager.get_reward(final_check=True)[0])
            self._terminated = bool(self.env.is_success(env_idx=0))
            limit = min(
                self.env.step_lim, self.task_config.get("max_episode_steps", self.env.step_lim)
            )
            self._truncated = bool(self.env.take_action_cnt[0] >= limit or self.env.end_flag[0])
        return (
            self.get_obs(),
            rewards,
            self._terminated,
            self._truncated,
            {
                "success": self._terminated,
                "executed_steps": executed,
                **(getattr(self, "_native_benchmark_episode", None) or {}),
            },
        )

    def check_seeds(self, seeds: list[int]) -> list[bool]:
        """Check saved-layout readability, or random seed range, without reset."""
        result = []
        for seed in seeds:
            if self.random:
                result.append(isinstance(seed, (int, np.integer)) and 0 <= seed < 1_000_000_000)
                continue
            try:
                self.env.seed_manager.get_seed_scene_info(seed)
                result.append(True)
            except (ValueError, OSError):
                result.append(False)
        return result

    def close(self, clear_cache: bool = True) -> None:
        """Release cameras, Replicator and the app, once, on their owning thread."""
        if self._closed:
            return
        if threading.current_thread() is not threading.main_thread():
            raise RuntimeError("Isaac teardown must run on the main thread")
        self._closed = True
        shared = self.task_config.get("shared_world", False)
        benchmark_fast_close = (getattr(self, "_native_benchmark_rng", None) is not None
                                and self.task_config.get("native_benchmark_fast_close", False))
        nonblocking = shared or benchmark_fast_close or getattr(self, "_candidate_nonblocking_close", False)
        try:
            try:
                self._close_capture_manager()
            except Exception:
                logger.exception("Failed to release RoboDojo camera products")
                raise
            finally:
                if self.app is not None:
                    if nonblocking:
                        self._stop_replicator(wait=False)
                    else:
                        self._stop_replicator()
        finally:
            if self.app is not None:
                try:
                    if nonblocking:
                        try:
                            if benchmark_fast_close and self.task_config.get("headless", True):
                                self._close_headless_stage_window()
                        finally:
                            # Unsubscribe even when stage-window shutdown fails.
                            scene = getattr(self.env, "sim", None)
                            if scene is not None:
                                scene.close()
                finally:
                    try:
                        if getattr(self, "_mdl_cache_aliases", None) is not None:
                            self._mdl_cache_aliases.close()
                    finally:
                        if nonblocking:
                            self.app.close(wait_for_replicator=False)
                        else:
                            self.app.close()
            if clear_cache:
                import gc

                gc.collect()

    @staticmethod
    def _close_headless_stage_window() -> None:
        """Unsubscribe the display-only stage window before headless Kit closes."""
        import omni.kit.app

        manager = omni.kit.app.get_app().get_extension_manager()
        name = "omni.kit.window.stage"
        if manager.is_extension_enabled(name):
            manager.set_extension_enabled_immediate(name, False)
            if manager.is_extension_enabled(name):
                raise RuntimeError("Could not close the headless Kit stage window")

    def _close_capture_manager(self) -> None:
        manager = getattr(self.env, "capture_manager", None)
        if manager is None:
            manager = getattr(getattr(self.env, "obs_manager", None), "capture_manager", None)
        destroy = getattr(manager, "destroy", None)
        if callable(destroy):
            if not hasattr(manager, "per_camera_render_products"):
                # Older external source trees leave detaching to the bridge.
                for camera in manager.tiled_cameras:
                    for annotator in camera._annotators.values():
                        annotator.detach([camera._render_product_path])
                    camera._annotators.clear()
            destroy()

    @staticmethod
    def _stop_replicator(*, wait: bool = True) -> None:
        import omni.replicator.core as rep
        from omni.syntheticdata import SyntheticData

        # Destroyed camera graphs must not be evaluated on the next app tick.
        # usd=False clears cached handles after capture.destroy removed graphs.
        SyntheticData.Get().reset(usd=False)
        rep.orchestrator.set_capture_on_play(False)
        rep.orchestrator.stop()
        if wait:
            rep.orchestrator.wait_until_complete()


def _worker(connection, task_config: dict, n_envs: int | None = None) -> None:
    """Serve one native scene on the worker's main thread."""
    native = None
    clear_cache = False
    try:
        if n_envs is None:
            native = NativeEnv(task_config)
        else:
            from robodojo_runtime.arena_exec_audit import verify_exec_allocator
            from robodojo_runtime.shared_world import (
                SharedWorld, _CandidateUnstable, RandomSceneUnstableExhausted,
            )

            verify_exec_allocator("world")
            # This config was deserialized in the child. Keep the launcher
            # control field out of both the task config and simulator state.
            initial_launch = task_config.pop("_cancel_initial_launch", False)
            startup_options = {}
            if initial_launch is True and task_config.get("shared_world_startup_retry") is True:
                startup_options["startup_rpc_closed"] = connection.startup_rpc_closed
            native = SharedWorld(task_config, n_envs, fast_shutdown=True, **startup_options)
            if task_config.get("shared_world_capture_mode") == "zero_delay":
                native._watch_cold_capture = connection.watch_cold_capture
        connection.send((True, None))
        while True:
            request = connection.recv()
            method, args = request[:2]
            rpc_deadline = request[2] if len(request) >= 3 else None
            init_limited = request[3] if len(request) == 4 else False
            if method == "close" and n_envs is not None:
                # Kit exits the owned process during fast shutdown. Let the
                # caller receive the acknowledgement and reap the worker.
                connection.send((True, None))
                clear_cache = args[0]
                break
            try:
                if n_envs is not None:
                    native._rpc_deadline = rpc_deadline
                    native._rpc_initialization_limited = init_limited
                result = getattr(native, method)(*args)
                connection.send((True, result))
            except Exception as error:  # noqa: BLE001 - preserve native errors across the process boundary
                detail = traceback.format_exc()
                if n_envs is not None:
                    # Only these exact candidate exceptions are audited to be
                    # raised before resident commit. Never parse the traceback.
                    safe = (method == "reset" and getattr(native, "_usable", False) is True
                            and type(error) in (_CandidateUnstable, RandomSceneUnstableExhausted))
                    metadata = {"version": 1, "reset_safety":
                                "audited_candidate_precommit" if safe else "unknown"}
                    connection.send((False, detail, metadata))
                else:
                    connection.send((False, detail))
            finally:
                if n_envs is not None:
                    native._rpc_deadline = None
                    native._rpc_initialization_limited = False
            if method == "close":
                break
    except EOFError:
        pass
    except BaseException:  # noqa: BLE001 - report startup failure to the owner
        connection.send((False, traceback.format_exc()))
    finally:
        if native is not None:
            native.close(clear_cache)
        connection.close()


class _RemoteEnv:
    def __init__(self, task_config: dict, *, n_envs: int | None = None, initialization_deadline=None):
        self._shared_worker = None
        if n_envs is not None:
            from robodojo_runtime.worker_lifecycle import SharedWorker

            self._shared_worker = SharedWorker(_worker, task_config, n_envs,
                                               initialization_deadline=initialization_deadline)
            return
        context = multiprocessing.get_context("spawn")
        self.connection, child = context.Pipe()
        self.process = context.Process(target=_worker, args=(child, task_config))
        self.process.start()
        child.close()
        try:
            self._receive()
        except BaseException:
            self.connection.close()
            self.process.join()
            raise

    def _receive(self):
        ok, result = self.connection.recv()
        if not ok:
            raise RuntimeError(result)
        return result

    def call(self, method: str, *args):
        if self._shared_worker is not None:
            return self._shared_worker.call(method, *args)
        self.connection.send((method, args))
        return self._receive()

    def close(self, clear_cache: bool):
        if self._shared_worker is not None:
            self._shared_worker.close(clear_cache)
            return
        try:
            self.call("close", clear_cache)
        finally:
            self.connection.close()
            self.process.join()


def _world_severity_summary(info, index):
    counts = info.get('recognized_kit_severity_counts')
    if not isinstance(counts, dict):
        return None
    allowed = {'reader_active', 'writer_active', 'line_classification_truncated',
               'stream_integrity_failure', 'storage_mismatch', 'bytes_discarded'}
    raw_reasons = counts.get('incomplete_reasons', ())
    reasons = [x for x in raw_reasons if isinstance(x, str) and x in allowed] if isinstance(raw_reasons, (list, tuple)) else []
    values = {name: value if type(value := counts.get(name)) is int and value >= 0 else 0
              for name in ('error', 'fatal')}
    return {'world_index': index, **values, 'complete': counts.get('complete') is True and not reasons,
            'incomplete_reasons': reasons,
            'scope': 'recognized inherited streams only; counts include first gate event'}


def _open_shared_world(config, lanes, deadline):
    if deadline is None:
        return _RemoteEnv(config, n_envs=lanes)
    if time.monotonic() >= deadline:
        raise TimeoutError("RoboDojo initialization budget expired before World startup")
    return _RemoteEnv(config, n_envs=lanes, initialization_deadline=deadline)


class _SharedWorldGroup:
    """Dispatch a stage batch to its independent simulator processes in slot order."""

    def __init__(self, config, n_envs, lanes_per_world, *, startup_deadline=None, prepare=None):
        self.lanes_per_world = lanes_per_world
        self.reset_concurrency = config.get("shared_world_reset_concurrency", n_envs // lanes_per_world)
        if type(self.reset_concurrency) is not int or self.reset_concurrency < 1:
            raise ValueError("shared_world_reset_concurrency must be a positive integer")
        self._zero_delay_cold_capture_pending = config.get("shared_world_capture_mode") == "zero_delay"
        self.worlds = []
        self._lock = threading.Lock()
        self._close_lock = threading.Lock()
        self._failure_cleanup_error = None
        self._failure_event_error = None
        self._close_errors = ()
        self._close_error_metadata = ()
        self._failed_close_worlds = ()
        output_root = Path(config.get("save_dir", os.getcwd())) / f"world_group_{uuid4().hex}"
        try:
            for index in range(n_envs // lanes_per_world):
                world_config = dict(config)
                world_config["save_dir"] = str(output_root / f"world_{index}")
                if world_config.get("layout_rng_seed") is not None:
                    world_config["layout_rng_lane_offset"] = config.get("layout_rng_lane_offset", 0) + index * lanes_per_world
                if prepare is not None:
                    world_config = prepare(world_config)
                self.worlds.append(_open_shared_world(world_config, lanes_per_world, startup_deadline))
        except BaseException as error:
            self._close_after_failure()
            prior = getattr(error, "robodojo_failure", {})
            prior_cleanup = prior.get("cleanup_status")
            if prior.get("state_invalid") is not True or self._close_errors:
                error._robodojo_ambiguous_group_failure = True
            # A constructor that raised without returning an owner cannot be
            # declared reaped merely because the already-created peers closed.
            cleanup = ("failed" if self._failure_cleanup_error or prior_cleanup == "failed" else
                       "completed" if prior_cleanup == "completed" else "unknown")
            record_failure(error, phase="startup", category=prior.get("category", failure_category(error)),
                           state_invalid=True, cleanup_status=cleanup,
                           kit_severity=prior.get("kit_severity", "unknown"))
            if prior.get("secondary_failures"):
                error.robodojo_failure["secondary_failures"] = list(prior["secondary_failures"])
            if prior.get("secondary_kit_events"):
                error.robodojo_failure["secondary_kit_events"] = [
                    {**event, "world_index": index if event.get("world_index") is None else event["world_index"]}
                    for event in prior["secondary_kit_events"]
                ]
            if isinstance(prior.get("recognized_kit_severity_counts"), dict):
                summary = _world_severity_summary(prior, index)
                error.robodojo_failure["recognized_kit_severity_counts"] = summary
                error.robodojo_failure['world_kit_severity_summaries'] = [summary]
            self._attach_close_events(error)
            raise

    def call(self, method, *args):
        with self._lock:
            worlds = self.worlds
            if not worlds:
                raise RuntimeError("RoboDojo shared world group is closed")
            if method == "check_seeds":
                # All worlds use the same layout inventory and seed validation.
                try:
                    return worlds[0].call(method, *args)
                except BaseException as error:
                    self._record_group_failure(error, method)
                    raise
            if method == "reset":
                indices, seeds = args
                requests = {}
                for index, seed in zip(indices, seeds):
                    world, lane = divmod(index, self.lanes_per_world)
                    lanes, local_seeds = requests.setdefault(world, ([], []))
                    lanes.append(lane)
                    local_seeds.append(seed)
            elif method == "step":
                (actions,) = args
                requests = {
                    i: (actions[i * self.lanes_per_world:(i + 1) * self.lanes_per_world],)
                    for i in range(len(worlds))
                }
            elif method in ("world_topology", "get_obs"):
                requests = {i: () for i in range(len(worlds))}
            else:
                raise ValueError(f"Unknown shared world group method {method!r}")
            if not requests:
                return None
            try:
                # Each socket has one caller. Isaac and all Kit work stay on
                # the main thread of each world's own process.
                items = list(requests.items())
                # The first observation also uploads RTX resources. Use the card's reset
                # limit once, including callers that request a step immediately after reset.
                cold_capture = self._zero_delay_cold_capture_pending and method in ("get_obs", "step")
                width = min(len(items), self.reset_concurrency) if method == "reset" or cold_capture else len(items)
                results = []
                for offset in range(0, len(items), width):
                    pool = ThreadPoolExecutor(max_workers=width)
                    failed = False
                    submitted, pending = [], []
                    try:
                        for i, arguments in items[offset:offset + width]:
                            future = pool.submit(worlds[i].call, method, *arguments)
                            submitted.append((i, future))
                            pending.append(future)
                        done, _ = wait(pending, return_when=FIRST_EXCEPTION)
                        primary = next(((i, future.exception()) for i, future in submitted
                                        if future in done and not future.cancelled() and future.exception() is not None), None)
                        if primary is not None:
                            failed = True
                            # Cancel peers before a bounded drain; never block indefinitely
                            # just to collect secondary diagnostics from a stuck caller.
                            self._close_after_failure()
                            wait(pending, timeout=1.0)
                            self._collect_parallel_kit_events(primary[1], primary[0], submitted)
                            raise primary[1]
                        results.extend(future.result() for future in pending)
                    except BaseException as error:
                        if not failed:
                            # An interrupt while waiting must cancel the Worlds
                            # before executor shutdown; a hung peer must not delay
                            # propagation indefinitely.
                            failed = True
                            self._close_after_failure()
                            wait(pending, timeout=1.0)
                            self._collect_parallel_kit_events(error, None, submitted)
                        raise
                    finally:
                        pool.shutdown(wait=not failed, cancel_futures=failed)
                if cold_capture:
                    self._zero_delay_cold_capture_pending = False
                if method != "reset":
                    return [item for world_result in results for item in world_result]
            except BaseException as error:
                # A peer may have committed its step/reset before a world failed.
                # Discard the whole vector to prevent a retry from double-stepping.
                self._record_group_failure(error, method)
                raise

    @staticmethod
    def _collect_parallel_kit_events(primary, primary_index, submitted):
        prior = getattr(primary, "robodojo_failure", {})
        events, failures, summaries = [], [], []
        primary_summary = _world_severity_summary(prior, primary_index)
        if primary_summary is not None:
            summaries.append(primary_summary)
        for event in prior.get("secondary_kit_events", ()):
            events.append({**event, "world_index": primary_index if event.get("world_index") is None else event["world_index"]})
        for failure in prior.get("secondary_failures", ()):
            failures.append({**failure, "world_index": primary_index if failure.get("world_index") is None else failure["world_index"]})
        unobserved = []
        for index, future in submitted:
            if index == primary_index:
                continue
            if not future.done() or future.cancelled():
                unobserved.append(index)
                continue
            other = future.exception()
            info = getattr(other, "robodojo_failure", {}) if other is not None else {}
            peer_summary = _world_severity_summary(info, index)
            if peer_summary is not None:
                summaries.append(peer_summary)
            if info.get("category") == "kit_log_gate":
                events.append({"category": "kit_log_gate", "world_index": index,
                               "phase": info.get("phase", "unknown"),
                               "kit_severity": info.get("kit_severity", "unknown"),
                               "cleanup_status": info.get("cleanup_status", "unknown")})
            for event in info.get("secondary_kit_events", ()):
                events.append({**event, "world_index": index if event.get("world_index") is None else event["world_index"]})
            if info.get("category") in ("initialization_timeout", "cold_capture_timeout", "timeout"):
                failures.append({"world_index": index, "phase": info.get("phase", "unknown"),
                                 "category": info["category"], "cleanup_status": info.get("cleanup_status", "unknown")})
            for failure in info.get("secondary_failures", ()):
                failures.append({**failure, "world_index": index if failure.get("world_index") is None else failure["world_index"]})
        # A cancelled, missing or failed peer can conceal another error. An
        # opt-in startup retry needs positive evidence from every submitted peer.
        primary._robodojo_ambiguous_group_failure = (
            primary_index is None or any(i != primary_index and (
                not future.done() or future.cancelled() or future.exception() is not None
            ) for i, future in submitted)
        )
        primary._robodojo_parallel_secondary_failures = failures
        primary._robodojo_parallel_kit_events = events
        primary._robodojo_unobserved_peer_worlds = unobserved
        primary._robodojo_primary_world_index = primary_index
        primary._robodojo_parallel_kit_summaries = summaries

    def _record_group_failure(self, error, method):
        self._close_after_failure()
        prior = getattr(error, "robodojo_failure", {})
        if (prior.get("cleanup_status") != "completed" or prior.get("state_invalid") is not True
                or getattr(self, "_close_errors", None) != ()):
            error._robodojo_ambiguous_group_failure = True
        phase = prior.get("phase", method)
        record_failure(error, phase=phase, category=prior.get("category", failure_category(error)),
                       state_invalid=True,
                       cleanup_status="failed" if self._failure_cleanup_error or prior.get("cleanup_status") == "failed" else "completed",
                       kit_severity=prior.get("kit_severity", "unknown"))
        failures = getattr(error, "_robodojo_parallel_secondary_failures", prior.get("secondary_failures", ()))
        if failures:
            error.robodojo_failure["secondary_failures"] = list(failures)
        events = getattr(error, "_robodojo_parallel_kit_events", prior.get("secondary_kit_events", ()))
        if events:
            error.robodojo_failure["secondary_kit_events"] = list(events)
        unobserved = getattr(error, "_robodojo_unobserved_peer_worlds", ())
        if unobserved:
            error.robodojo_failure["unobserved_peer_worlds"] = list(unobserved)
        counts = prior.get("recognized_kit_severity_counts")
        if isinstance(counts, dict):
            error.robodojo_failure["recognized_kit_severity_counts"] = _world_severity_summary(
                prior, getattr(error, "_robodojo_primary_world_index", None))
        summaries = getattr(error, "_robodojo_parallel_kit_summaries", ())
        if summaries:
            error.robodojo_failure['world_kit_severity_summaries'] = list(summaries)
        self._attach_close_events(error)

    def _attach_close_events(self, primary):
        # A peer can emit its own Kit event while the primary error is being
        # handled. Expose structured, non-sensitive fields to the caller/Ray
        # without replacing the original exception or conflating cleanup state.
        events, summaries = [], []
        for index, error, info in getattr(self, "_close_error_metadata", ()):
            if error is primary or info.get("category") != "kit_log_gate":
                continue
            summary = _world_severity_summary(info, index)
            if summary is not None:
                summaries.append(summary)
            events.append({
                "category": "kit_log_gate",
                "world_index": index,
                "phase": info.get("phase") if info.get("phase") in
                         ("startup", "call", "step", "reset", "close", "get_obs", "world_topology") else "unknown",
                "kit_severity": info.get("kit_severity") if info.get("kit_severity") in
                                ("error", "fatal", "unknown") else "unknown",
                "cleanup_status": info.get("cleanup_status") if info.get("cleanup_status") in
                                  ("completed", "failed", "unknown") else "unknown",
            })
        if events or summaries:
            if not isinstance(getattr(primary, "robodojo_failure", None), dict):
                record_failure(primary, phase="close", category=failure_category(primary),
                               state_invalid=True, cleanup_status="failed", kit_severity="unknown")
            existing = primary.robodojo_failure.setdefault("secondary_kit_events", [])
            for event in events:
                if event not in existing:
                    existing.append(event)
            world_summaries = primary.robodojo_failure.setdefault('world_kit_severity_summaries', [])
            for summary in summaries:
                old = next((x for x in world_summaries if x['world_index'] == summary['world_index']), None)
                if old is None:
                    world_summaries.append(summary)
                else:
                    for severity in ('error', 'fatal'):
                        old[severity] = max(old[severity], summary[severity])
                    old['complete'] = old['complete'] and summary['complete']
                    old['incomplete_reasons'] = sorted(set(old['incomplete_reasons'] + summary['incomplete_reasons']))

    def _close_worlds(self, clear_cache):
        worlds, self.worlds = self.worlds, []
        errors = []
        indices = []
        unresolved = []
        for index, world in enumerate(worlds):
            try:
                world.close(clear_cache)
            except BaseException as error:
                errors.append(error)
                indices.append(index)
                if getattr(error, "robodojo_failure", {}).get("cleanup_status") != "completed":
                    unresolved.append((index, world))
        # A signal can interrupt one close, but every peer is still attempted.
        # Retain handles whose cleanup did not complete for diagnosis/recovery.
        self._failed_close_worlds = tuple(unresolved)
        self._close_error_indices = tuple(indices)
        return errors

    def _close_after_failure(self):
        try:
            self.close(False)
        except Exception as error:
            prior = getattr(error, "robodojo_failure", {})
            if self._failure_cleanup_error is None and prior.get("cleanup_status") != "completed":
                self._failure_cleanup_error = error
            if self._failure_cleanup_error is not None:
                logger.exception("Failed to clean up a partial RoboDojo world group")
            else:
                logger.exception("World reported an event while group cleanup completed")

    def close(self, clear_cache):
        # SharedWorker.close can interrupt an outstanding RPC; allow a caller
        # to cancel even while the dispatch thread is waiting for a world.
        with self._close_lock:
            if self._failure_cleanup_error is not None:
                raise RuntimeError("RoboDojo shared world group cleanup previously failed") from self._failure_cleanup_error
            errors = self._close_worlds(clear_cache)
            if errors:
                self._close_errors = tuple(errors)
                self._close_error_metadata = tuple(
                    (index, error, dict(info) if isinstance(info := getattr(error, "robodojo_failure", None), dict) else {})
                    for index, error in zip(self._close_error_indices, errors)
                )
                cleanup_errors = [error for error in errors if
                                  getattr(error, "robodojo_failure", {}).get("cleanup_status") != "completed"]
                event_errors = [error for error in errors if error not in cleanup_errors]
                if event_errors:
                    self._failure_event_error = event_errors[0]
                if cleanup_errors:
                    self._failure_cleanup_error = cleanup_errors[0]
                    # Preserve the first error while not claiming all peers
                    # were cleaned up if a later World reported failure.
                    info = getattr(errors[0], "robodojo_failure", None)
                    if isinstance(info, dict):
                        info["cleanup_status"] = "failed"
                # Propagate user/process interrupts after all peer closes have
                # been attempted, even if an ordinary error preceded them.
                primary = next((error for error in errors if not isinstance(error, Exception)), errors[0])
                if primary is not errors[0] and cleanup_errors:
                    record_failure(primary, phase="close", category=failure_category(primary),
                                   state_invalid=True, cleanup_status="failed")
                if len(errors) > 1 and hasattr(primary, "add_note"):
                    primary.add_note(f"{len(errors) - 1} additional World close error(s); "
                                     f"{len(cleanup_errors)} cleanup failure(s)")
                self._attach_close_events(primary)
                raise primary


class VectorEnv:
    """RLinf bridge with globally indexed reset seeds.

    task_config accepts task_name, env_cfg_type, eval_seed, source_root, save_dir,
    cuda_device, headless, random, max_episode_steps, action_dims, shared_world
    and shared_world_timeouts. shared_world_camera_mode defaults to tiled;
    per_camera creates one render product per lane and camera.
    Vector actions and state use left arm, right arm, left gripper, right
    gripper ordering; action_dims defaults to (6, 6, 1, 1) for ARX-X5.
    Dictionary chunks have those four joint keys, each shaped (N, H, width).
    """

    supports_shared_world = True
    supports_shared_world_groups = True
    supports_shared_world_startup_retry = True

    def __init__(self, task_config: dict, n_envs: int, env_seeds: list[int]):
        _validate_eval_seed(task_config.get("eval_seed", 0))
        if n_envs <= 0 or len(env_seeds) != n_envs:
            raise ValueError("n_envs must be positive with one seed per slot")
        benchmark_enabled = _native_benchmark_stream(task_config, n_envs) is not None
        _check_asset_profiles(task_config)
        self.n_envs = n_envs
        self.env_seeds = list(env_seeds)
        self.action_dims = tuple(task_config.get("action_dims", DEFAULT_ACTION_DIMS))
        self._closed = False
        self._native_benchmark_enabled = benchmark_enabled
        self.envs = []
        self._shared = None
        shared_world = task_config.get("shared_world", False)
        if not isinstance(shared_world, bool):
            raise ValueError("shared_world must be a boolean")
        lanes_per_world = task_config.get("shared_world_lanes_per_world", n_envs)
        if "shared_world_lanes_per_world" in task_config and (
            not shared_world or type(lanes_per_world) is not int
            or lanes_per_world <= 0 or n_envs % lanes_per_world
        ):
            raise ValueError(
                "shared_world_lanes_per_world requires shared_world=True "
                "and a positive integer divisor of n_envs"
            )
        camera_mode = _shared_world_camera_mode(task_config)
        if camera_mode == "per_camera":
            raise RuntimeError("per_camera is disabled pending warm-reset physics validation")
        from robodojo_runtime.startup_retry import InitialWorldRetry, validate_startup_retry

        if validate_startup_retry(task_config):
            from robodojo_runtime.startup_retry import InitialWorldLogs
            from robodojo_runtime.worker_lifecycle import initialization_timeout

            budget = initialization_timeout(task_config)
            deadline = None if budget is None else time.monotonic() + budget
            config = deepcopy(task_config)
            root = Path(config.get("save_dir", os.getcwd())) / f"startup_{uuid4().hex}"

            first_logs = InitialWorldLogs()

            def create(attempt):
                current = {**deepcopy(config), "save_dir": str(root / f"attempt_{attempt}"),
                           "_cancel_initial_launch": attempt == 1}
                logs = first_logs if attempt == 1 else InitialWorldLogs()
                if lanes_per_world == n_envs:
                    return _open_shared_world(logs.prepare(current), n_envs, deadline)
                return _SharedWorldGroup(current, n_envs, lanes_per_world, startup_deadline=deadline,
                                         prepare=logs.prepare)

            self._shared = InitialWorldRetry(create, n_envs, first_logs.confirm)
            return
        if shared_world:
            if lanes_per_world == n_envs:
                self._shared = _RemoteEnv(dict(task_config), n_envs=n_envs)
            else:
                self._shared = _SharedWorldGroup(task_config, n_envs, lanes_per_world)
            return
        try:
            for index in range(n_envs):
                config = dict(task_config)
                if n_envs > 1:
                    config["save_dir"] = str(
                        Path(config.get("save_dir", os.getcwd())) / f"env_{index}"
                    )
                self.envs.append(NativeEnv(config) if n_envs == 1 else _RemoteEnv(config))
        except BaseException:
            self.close(False)
            raise

    def _call(self, index: int, method: str, *args):
        env = self.envs[index]
        return (
            env.call(method, *args) if isinstance(env, _RemoteEnv) else getattr(env, method)(*args)
        )

    def reset(self, env_idx=None, env_seeds=None) -> None:
        """Reset selected slots without changing the other scenes."""
        seeds = self.env_seeds if env_seeds is None else list(env_seeds)
        if len(seeds) != self.n_envs:
            raise ValueError("env_seeds must contain one seed per global slot")
        indices = (
            list(range(self.n_envs))
            if env_idx is None
            else ([env_idx] if isinstance(env_idx, (int, np.integer)) else list(env_idx))
        )
        if len(set(indices)) != len(indices) or any(i < 0 or i >= self.n_envs for i in indices):
            raise IndexError("invalid or duplicate environment index")
        if self._shared is not None:
            self._shared.call("reset", indices, [seeds[index] for index in indices])
            for index in indices:
                self.env_seeds[index] = seeds[index]
            return
        for index in indices:
            self._call(index, "reset", seeds[index])
            self.env_seeds[index] = seeds[index]

    def get_obs(self) -> list[dict]:
        """Return observations for every slot in slot order."""
        if self._shared is not None:
            return self._shared.call("get_obs")
        return [self._call(i, "get_obs") for i in range(self.n_envs)]

    def step(self, actions) -> tuple:
        """Execute (N,H,A) vectors or four joint-key arrays, without auto-reset."""
        if isinstance(actions, dict):
            parts = [np.asarray(actions[key]) for key in JOINT_KEYS]
            for part, width in zip(parts, self.action_dims):
                if part.ndim != 3 or part.shape[2] != width:
                    raise ValueError("dictionary actions require (N,H,joint width)")
            actions = np.concatenate(parts, axis=-1)
        actions = np.asarray(actions)
        if (
            actions.ndim != 3
            or actions.shape[0] != self.n_envs
            or actions.shape[1] < 1
            or actions.shape[2] != sum(self.action_dims)
        ):
            raise ValueError("actions must have shape (N, positive H, sum(action_dims))")
        if not np.isfinite(actions).all():
            raise ValueError("actions must be finite")
        results = (
            self._shared.call("step", actions)
            if self._shared is not None
            else [self._call(i, "step", actions[i]) for i in range(self.n_envs)]
        )
        obs, rewards, terminated, truncated, infos = zip(*results)
        return (
            list(obs),
            np.asarray(rewards, dtype=np.float32),
            np.asarray(terminated, dtype=bool),
            np.asarray(truncated, dtype=bool),
            list(infos),
        )

    def world_topology(self) -> list[dict]:
        """Return the live process ID and lane count per shared world in slot order."""
        if self._shared is None:
            if not self._native_benchmark_enabled:
                raise RuntimeError("world_topology requires shared_world=True")
            return self._call(0, "world_topology")
        return self._shared.call("world_topology")

    def check_seeds(self, seeds: list[int]) -> list[bool]:
        """Validate seeds against the native layout inventory."""
        if self._shared is not None:
            return self._shared.call("check_seeds", seeds)
        return self._call(0, "check_seeds", seeds)

    def close(self, clear_cache: bool = True) -> None:
        """Close every owned slot even if one slot reports a cleanup error."""
        if self._closed:
            return
        if self._shared is not None:
            self._shared.close(clear_cache)
            self._closed = True
            return
        if self.n_envs == 1 and threading.current_thread() is not threading.main_thread():
            raise RuntimeError("Isaac teardown must run on the main thread")
        self._closed = True
        errors = []
        for env in self.envs:
            try:
                env.close(clear_cache)
            except Exception as error:  # noqa: BLE001 - release the remaining slots too
                errors.append(error)
        if errors:
            raise errors[0]
