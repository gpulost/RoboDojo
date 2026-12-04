"""Run the native task reset and reward registration against pinned saved layouts on CPU.

Pass --assets-root (the parent of Assets), --layout-manifest and --trajectory-manifest.
The default layout IDs are 0, 1 and 2. Pass --all-layouts to audit every manifest
entry, including variants with different layout counts, or select --layout-ids.
The manifests are trusted inputs. Only size- and SHA256-verified files are consumed.
The scene supplies saved poses, category names as descriptions and 0.1-m cube bbox
fixtures. Selected joint and garment checks also run against two controlled states.
There are no live joints, garment/fluid particles, cameras or simulator.
Missing support recordings use a one-frame fixture and are listed in the output.
"""

import argparse
from collections import Counter
from contextlib import redirect_stdout
import hashlib
import importlib
import io
import itertools
import json
import os
from pathlib import Path
import pickle
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np


SOURCE = Path(__file__).resolve().parents[1] / "robodojo_runtime" / "_source"
OBJECT_TYPES = ("Rigid", "Geometry", "Articulation", "Dynamic", "Garment", "Fluid")


def verified_bytes(root, record):
    path = root / record["path"]
    if not path.is_file():
        return None
    raw = path.read_bytes()
    if len(raw) != record["size"] or hashlib.sha256(raw).hexdigest() != record["sha256"]:
        return None
    return raw


class SavedLayout:
    def __init__(self):
        self.rows = [{}, {}, {}]
        self.instance_type_by_env = [{}, {}, {}]
        self.allowed = set()

    def bind(self, lane, layout):
        self.rows[lane] = {}
        self.instance_type_by_env[lane] = {}
        for kind in OBJECT_TYPES:
            for category, records in layout.get(kind, {}).items():
                for i, record in enumerate(records):
                    name = record.get("label") or f"{kind}-{category}-{i}"
                    self.rows[lane][name] = dict(
                        record, model_id=record.get("category_idx"), model_name=category, inst_name=name
                    )
                    self.instance_type_by_env[lane][name] = kind.lower()

    def get_layout_records(self, env_idx, kind):
        assert env_idx in self.allowed
        return [r for n, r in self.rows[env_idx].items() if self.instance_type_by_env[env_idx][n] == kind.lower()]

    def get_instance_name(self, label, env_idx):
        assert env_idx in self.allowed
        return label if label in self.rows[env_idx] else None

    def get_instance_metadata(self, env_idx, inst_name):
        assert env_idx in self.allowed
        return self.rows[env_idx][inst_name]

    def get_instance_pose(self, env_idx, label=None, inst_name=None):
        row = self.get_instance_metadata(env_idx, inst_name or label)
        return np.array(row["default_pos"]), np.array(row["default_ori"])

    def get_labels_by_prefix(self, env_idx, prefix):
        assert env_idx in self.allowed
        return [r["label"] for r in self.rows[env_idx].values() if (r.get("label") or "").startswith(prefix)]

    def get_label_descriptions(self, env_idx, label):
        return [self.get_instance_metadata(env_idx, label)["model_name"]]

    def get_instance_bbox_vertices(self, inst_name, env_idx):
        assert env_idx in self.allowed
        return np.array(list(itertools.product((-.05, .05), repeat=3)))

    def get_scene_object(self, env_idx, inst_name):
        assert env_idx in self.allowed
        return SimpleNamespace(get_all_joints_info=lambda: {})


class CPUEnv:
    def __init__(self, config, app, **kwargs):
        self.num_envs = 3
        self.dt = .004
        self.env_seed_list = [0, 0, 0]
        self.seeds = [0, 0, 0]
        self.scene_manager = SimpleNamespace(layout_manager=SavedLayout(), env_origins=np.zeros((3, 3)))
        self.robot_manager = SimpleNamespace(robot_list=[])

    def get_env_seed(self, lane):
        return self.seeds[lane]

    def get_episode_layout_id(self, lane):
        return self._episode_layout_ids[lane]


def one_frame_demo():
    arm = {"position": [0.] * 7, "velocity": [0.] * 7}
    eef = {"position": [0.] * 2, "velocity": [0.] * 2}
    return {
        "joint_path": [[{"support_arm0_joint_state": arm, "support_ee0_joint_state": eef}]],
        "target_label": [f"target{i}" for i in range(5)],
        "aim_label": [f"aim{i}" for i in range(5)],
        "target_place_tag": [f"tag{i}" for i in range(5)],
    }


def registered_predicates(sequence):
    if isinstance(sequence, tuple) and len(sequence) == 2 and isinstance(sequence[0], str) and isinstance(sequence[1], dict):
        yield sequence
    elif isinstance(sequence, (list, tuple)):
        for child in sequence:
            yield from registered_predicates(child)


# These predicates require only labels, saved root poses and/or the bbox fixture.
POSE_PREDICATES = {
    "is_A_up_B", "is_A_cover_B", "is_A_in_B", "is_A_on_B_bottom", "is_A_on_B_left", "is_A_xy_distance_close_to_pos",
    "is_AB_xy_distance_within_threshold", "is_all_A_in_B", "is_axis_up", "is_in_line", "is_labels_axis_difference_in_range",
    "is_lift", "is_moved", "is_not_moved", "is_qpos_close", "is_stacked", "is_A_point_above_B_point_by_z_range",
}


def evaluate_registered_pose_checks(reward, lane):
    calls = Counter()
    for row in (reward.check_list, reward.final_check_list, reward.trigger_check_list, reward.score_list, reward.query_list):
        for name, args in registered_predicates(row[lane]):
            if name not in POSE_PREDICATES or name in calls:
                continue
            if any(value is not None for k, value in args.items() if "functional_point" in k or "support_point" in k):
                continue
            value = reward.call_func_parser((name, args), lane)
            assert value in (0., 1.), (name, value)
            calls[name] += 1
    return calls


def evaluate_controlled_check(reward, lane):
    """Verify both sides of a native registered joint or garment threshold on known states."""
    layout = reward.func_parser.layout_manager
    for row in (reward.check_list, reward.trigger_check_list):
        for name, args in registered_predicates(row[lane]):
            if name == "is_joint_position_below_ratio":
                metadata = {"passive": {"functional": {args["tag"]: {"parent_joint": ["joint"]}}}}
                positions = iter([0., 1.])
                instance = SimpleNamespace(get_joint_info=lambda joint: {"position": next(positions), "lower": 0., "upper": 1.})
            elif name == "is_garment_pointA_close_to_pointB_by_x_range":
                metadata = {"passive": {"functional": {args["point_A"]: {"id": [0]}, args["point_B"]: {"id": [1]}}}}
                distances = iter([(args["x_upper"] + args["x_lower"]) / 2, args["x_upper"] + 1.])
                def vertices():
                    points = np.array([[next(distances), 0., 0.], [0., 0., 0.]])
                    return points, points, np.zeros(3), np.array([1., 0., 0., 0.])
                instance = SimpleNamespace(sample_mesh_vertices=vertices)
            else:
                continue
            with patch.object(layout, "get_instance_metadata", return_value=metadata), patch.object(
                layout, "get_scene_object", return_value=instance
            ):
                values = [reward.call_func_parser((name, args), lane) for _ in range(2)]
            assert values == [1., 0.], (name, values)
            return {name: 2}
    return {}


def peer_state(env, lane):
    reward = env.reward_manager
    rows = [v[lane] for v in vars(reward).values() if isinstance(v, list) and len(v) == env.num_envs]
    for name in ("push", "support_arm_action", "query_support_times", "support_checked", "pending_support_check",
                 "garage_env_lim_dis"):
        if hasattr(env, name):
            rows.append(getattr(env, name)[lane])
    parser = reward.func_parser
    rows.extend((parser.pre_state[lane], parser.robot_origin_endpose[lane], parser.joint_ratio_transition_state[lane],
                 env.success[lane], env.obs_manager.desc_manager.instruction[lane]))
    trajectories = getattr(env, "traj", None)
    if isinstance(trajectories, dict):
        rows.extend(id(controls[lane]) for controls in trajectories.values())
    return repr(rows)


def audit_variant(task, layouts, load_demo):
    from src.collect_client.collect_env import create_collect_env

    config = SimpleNamespace(collect_cfg={
        "task_name": task, "config_name": "arx_x5", "num_envs": 3, "observation": {"collect_freq": 25},
    })
    module = importlib.import_module(f"task.RoboDojo.tasks.{task}")
    with patch.object(module, "load_pkl", load_demo, create=True):
        env = create_collect_env(config, None, shared_world=True)
        reward = env.reward_manager
        reward.initialize(env)
        env.obs_manager.initialize(env, defer_templates=True)
        scene = env.scene_manager.layout_manager
        queue_index = {env.seed_manager.get_layout_file_id(i): i for i in env.seed_manager.seed_info}

        def reset(lane, idx):
            scene.allowed = {lane}
            scene.bind(lane, layouts[idx])
            env.seeds[lane] = 10_000 + 7 * idx
            instruction = env.obs_manager.sample_lane_instruction(lane, env.seeds[lane])
            assert instruction and "<" not in instruction and ">" not in instruction, repr(instruction)
            env.reset_task_lanes([lane], [queue_index[idx]])
            assert reward.check_list[lane] or reward.final_check_list[lane] or reward.trigger_check_list[lane]

        reset(2, min(layouts))
        snapshot = peer_state(env, 2)
        checks, controlled = Counter(), Counter()
        for idx in layouts:
            reset(1, idx)
            checks.update(evaluate_registered_pose_checks(reward, 1))
            controlled.update(evaluate_controlled_check(reward, 1))
            assert peer_state(env, 2) == snapshot, "reset or reward evaluation changed lane 2"
        assert checks or controlled, f"No predicate ran for {task}"
        return {"saved_pose": dict(checks), "controlled": dict(controlled)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets-root", required=True, type=Path)
    parser.add_argument("--layout-manifest", required=True, type=Path)
    parser.add_argument("--trajectory-manifest", required=True, type=Path)
    parser.add_argument("--tasks", nargs="+", help="Audit only these task variants")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--layout-ids", nargs="+", type=int, default=[0, 1, 2])
    selection.add_argument("--all-layouts", action="store_true")
    args = parser.parse_args()
    root = args.assets_root.resolve()
    os.environ["ROBODOJO_ASSETS_ROOT"] = str(root)
    sys.path.insert(0, str(SOURCE))
    # CollectEnv's live dependencies have no role in dispatching a CPU reset.
    sys.modules["env.environment.task_env"] = SimpleNamespace(TaskEnv=CPUEnv)
    sys.modules["src.eval_client.traj_recorder"] = SimpleNamespace(TrajRecorder=lambda **kwargs: None)
    sys.modules["utils.cluttered_generator"] = SimpleNamespace(UnStableError=RuntimeError)
    sys.modules["env.seeding"] = SimpleNamespace(seed_everywhere=lambda *_: None)
    tasks = sorted(p.stem for p in (SOURCE / "task/RoboDojo/tasks").glob("*.py"))
    if args.tasks:
        unknown = set(args.tasks) - set(tasks)
        if unknown:
            raise ValueError(f"Unknown tasks: {sorted(unknown)}")
        tasks = args.tasks
    layouts = {task: {} for task in tasks}
    for record in json.loads(args.layout_manifest.read_bytes()):
        task, number = Path(record["path"]).stem.rsplit("_", 1)
        idx = int(number)
        if task in layouts and (args.all_layouts or idx in args.layout_ids):
            raw = verified_bytes(root, record)
            if raw is None:
                raise ValueError(f"Missing or unverified layout {record['path']}")
            layouts[task][idx] = json.loads(raw)

    trajectories = json.loads(args.trajectory_manifest.read_bytes())
    by_path = {m["path"]: m for m in trajectories["files"]}
    real, simulated = set(), set()

    def load_demo(path):
        relative = Path(path).relative_to(root).as_posix()
        raw = verified_bytes(root, by_path[relative])
        if raw is None:
            simulated.add(relative)
            return one_frame_demo()
        real.add(relative)
        return pickle.loads(raw)

    result = {}
    for task, entries in layouts.items():
        if not entries or (not args.all_layouts and set(entries) != set(args.layout_ids)):
            raise ValueError(f"Requested layout IDs unavailable for {task}: {sorted(entries)}")
        with redirect_stdout(io.StringIO()):
            result[task] = audit_variant(task, entries, load_demo)
    print(json.dumps({
        "layout_manifest": args.layout_manifest.name, "trajectory_revision": trajectories["revision"],
        "variants": len(tasks), "layouts": sum(map(len, layouts.values())),
        "layout_ids": {task: sorted(ids) for task, ids in layouts.items()} if args.all_layouts else args.layout_ids,
        "predicates": result, "real_support_recordings": sorted(real), "fixture_support_recordings": sorted(simulated),
    }, indent=2))


if __name__ == "__main__":
    main()
