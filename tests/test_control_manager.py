"""Control queues must support shared-world lane selection safely."""

import importlib.util
from pathlib import Path


def load_control_manager():
    path = (Path(__file__).parents[1] / "robodojo_runtime" / "_source" / "env"
            / "robot_manager" / "control_manager.py")
    spec = importlib.util.spec_from_file_location("robodojo_control_manager_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.ControlManager


def test_selected_queue_operations_preserve_unselected_when_requested():
    class Robot:
        def get_robot_obs_name(self):
            return []

    manager = load_control_manager()(3, Robot())
    manager.push([0, 1, 2], [[{}], [{}], [{}]])
    assert manager.get_empty([0], clear_unselected=False) == []
    manager.pop([0], clear_unselected=False)
    assert manager.get_empty([0, 1, 2], clear_unselected=False) == [0]
    manager.pop([2], clear_unselected=False)
    assert manager.get_empty([1], clear_unselected=False) == []


def test_legacy_queue_operations_still_clear_unselected():
    manager = load_control_manager()(2, object())
    manager.push([0, 1], [[{}], [{}]])
    assert manager.get_empty([0]) == []
    assert manager.control_queue[1].is_empty()


def test_reset_selected_preserves_peer_queues_and_previous_controls():
    manager = load_control_manager()(4, object())
    manager.push([0, 1, 2, 3], [[{}], [{}], [{}], [{}]])
    manager.prev_control = [{"lane": i} for i in range(4)]
    manager.reset_selected([3, 1])
    assert manager.control_queue[1].is_empty()
    assert manager.control_queue[3].is_empty()
    assert not manager.control_queue[0].is_empty()
    assert not manager.control_queue[2].is_empty()
    assert manager.prev_control == [{"lane": 0}, {}, {"lane": 2}, {}]


def test_substep_snapshot_matches_live_gripper_controls_and_expires():
    from types import SimpleNamespace

    import numpy as np
    import pytest

    class Tensor:
        def __init__(self, array):
            self.array = array

        def __getitem__(self, item):
            return Tensor(self.array[item])

        def detach(self):
            return self

        def cpu(self):
            return self

        def numpy(self):
            return self.array

    class Robots:
        def __init__(self):
            self.robot_list = [SimpleNamespace(
                gripper_name=name, ee_type="gripper", gripper_joint_indices=[1, 0],
                gripper_scale=[0.0, 1.0], gripper_move={"mimic": [0, -1, 0.1]},
            ) for name in ["left_ee", "right_ee"]]
            self.robot_key = [SimpleNamespace(data=SimpleNamespace(joint_pos=Tensor(
                np.array([[0, 0.3], [0, 0.4], [0, 0.7]], dtype=np.float32) + shift
            ))) for shift in (0, 0.1)]
            self.reads = 0

        def process_name(self, name):
            return name + "_joint_state"

        def restore_name(self, name):
            return name.removesuffix("_joint_state")

        def get_robot_by_gripper_name(self, name):
            return next(robot for robot in self.robot_list if robot.gripper_name == name)

        def get_robot_obs_name(self):
            return [self.process_name(robot.gripper_name) for robot in self.robot_list]

        def get_end_effector_real_val(self, robot, env_idx_list):
            self.reads += 1
            arm = self.robot_key[self.robot_list.index(robot)]
            return {i: arm.data.joint_pos.array[i, robot.gripper_joint_indices].copy()
                    for i in env_idx_list}

    robots = Robots()
    cls = load_control_manager()
    meta = cls.pop.__globals__["MetaControl"]({
        "left_ee_joint_state": {"position": [0.15], "velocity": [0.0]},
        "right_ee_joint_state": {"position": [0.95], "velocity": [0.0]},
    })
    def resolve():
        return [meta.get_action(robots, lane) for lane in (2, 0, 2)]

    manager = cls(3, robots)
    expected = resolve()
    assert robots.reads == 6
    with pytest.raises(RuntimeError, match="target failure"):
        with manager.gripper_snapshot():
            assert resolve() == expected
            robots.robot_key[0].data.joint_pos.array[:, 1] += 0.3
            assert resolve() == expected
            assert robots.reads == 6
            raise RuntimeError("target failure")
    assert not hasattr(robots, "_substep_gripper_positions")
    assert resolve() != expected
    assert robots.reads == 12


def test_collect_step_snapshots_before_physics_with_trace_enabled(monkeypatch, tmp_path):
    import json
    import sys
    from contextlib import contextmanager
    from types import SimpleNamespace

    from robodojo_runtime import source_root

    calls = []

    class Task:
        def __init__(self, config, app):
            self.num_envs = 2
            self.dt = 0.004
            self.env_seed_list = [0, 1]
            self.scene_manager = SimpleNamespace(layout_manager=SimpleNamespace())

        def step(self, *, meta_control_list):
            calls.append(('targets', meta_control_list))

        def sim_step(self, *, render):
            calls.append(('physics', render))

    @contextmanager
    def snapshot():
        calls.append('open')
        yield
        calls.append('close')

    def pop(lanes, *, clear_unselected):
        calls.append(('pop', lanes, clear_unselected))
        return ['control']

    modules = {
        'env.global_configs': dict(BENCHMARK='test', ROOT_DIR=str(tmp_path)),
        'env.observation_manager.obs_manager': dict(ObsManager=lambda **kwargs: None),
        'env.seed_manager.seed_manager': dict(SeedManager=lambda cfg: SimpleNamespace(init_eval=lambda: None)),
        'src.eval_client.traj_recorder': dict(TrajRecorder=lambda **kwargs: None),
        'utils.cluttered_generator': dict(UnStableError=RuntimeError),
        'task.test.task_registry': dict(load_task_class=lambda task_name: (task_name, Task)),
    }
    for name, attributes in modules.items():
        monkeypatch.setitem(sys.modules, name, SimpleNamespace(**attributes))
    monkeypatch.setenv('ROBODOJO_SUBSTEP_GRIPPER_SNAPSHOT', '1')
    monkeypatch.setenv('ROBODOJO_PERF_TRACE_DIR', str(tmp_path))
    path = source_root() / 'src/collect_client/collect_env.py'
    spec = importlib.util.spec_from_file_location('collect_gripper_test', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    world = module.create_collect_env(SimpleNamespace(collect_cfg={'task_name': 'pickup'}), None, shared_world=True)
    world.robot_manager = SimpleNamespace(control_manager=SimpleNamespace(gripper_snapshot=snapshot, pop=pop))
    world.step([0], preserve_unselected=True)
    assert calls == ['open', ('pop', [0], False), ('targets', ['control']), 'close', ('physics', False)]
    trace = json.loads(next(tmp_path.glob('phase-*.jsonl')).read_text())
    assert trace['phases']['control.gripper_snapshot']['count'] == 1
