"""The opt-in snapshot must reproduce actual original interpolation, exactly."""
import ast
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from robodojo_runtime.control_state_snapshot import controls_equal, snapshot_control_positions


def load_actual_expand():
    source = Path(__file__).resolve().parents[1] / 'robodojo_runtime/_source/src/collect_client/collect_env.py'
    module = ast.parse(source.read_text())
    function = next(node for node in module.body if isinstance(node, ast.FunctionDef) and node.name == '_expand_control_info')
    code = compile(ast.Module(body=[function], type_ignores=[]), str(source), 'exec')
    namespace = {'np': np, 'deepcopy': deepcopy}
    exec(code, namespace)
    return namespace['_expand_control_info']


class Manager:
    def __init__(self, robots, data):
        self.robot_list = robots
        self.robot_key = [SimpleNamespace(data=SimpleNamespace(joint_pos=values)) for values in data]
        self.num_envs = data[0].shape[0]
        self.reads = 0
    @staticmethod
    def process_name(name):
        return name
    def get_joint(self, robot, env_idx_list=None):
        self.reads += 1
        state = self.robot_key[self.robot_list.index(robot)].data.joint_pos.clone()
        return {i: np.array(deepcopy(state[i][robot.arm_joint_indices]).cpu()) if i in env_idx_list else None
                for i in range(self.num_envs)}
    def get_end_effector_real_val(self, robot, env_idx_list=None):
        self.reads += 1
        state = self.robot_key[self.robot_list.index(robot)].data.joint_pos.clone()
        return {i: np.array(deepcopy(state[i][robot.gripper_joint_indices]).cpu()) if i in env_idx_list else None
                for i in range(self.num_envs)}


class SnapshotControlTest(unittest.TestCase):
    def test_snapshot_matches_every_substep_and_does_not_write_state(self):
        rng = np.random.default_rng(19)
        robots = [SimpleNamespace(type='target', arm_name=f'arm{i}', gripper_name=f'grip{i}',
                                  ee_type='gripper', arm_joint_indices=[0,1,2,3,4,5],
                                  gripper_joint_indices=[6,7], gripper_scale=[-0.05,0.08],
                                  gripper_move={'mimic':[0,-1.,.02]}) for i in range(2)]
        tensors = [torch.tensor(rng.normal(size=(16,8)).astype(np.float32)) for _ in robots]
        originals = [x.clone() for x in tensors]
        manager = Manager(robots,tensors)
        env = SimpleNamespace(robot_manager=manager, obs_manager=SimpleNamespace(collect_interval=10))
        controls = []
        for i in range(16):
            control = {}
            for robot in robots:
                control[robot.arm_name] = {'position':rng.normal(size=6).tolist()}
                control[robot.gripper_name] = {'position':[float(rng.uniform(-.2,.2)),0.]}
            controls.append(control)
        expand = load_actual_expand()
        selected = [0,1,3,7,15]
        reference = [expand(env,controls[i],i) for i in selected]
        self.assertEqual(manager.reads, 4 * len(selected))
        snapshots = snapshot_control_positions(manager,selected,[controls[i] for i in selected])
        manager.reads = 0
        actual = [expand(env,controls[i],i,snapshot=snapshots[i]) for i in selected]
        self.assertEqual(manager.reads, 0)
        # Nested Python floats/lists must match exactly at every interpolation step,
        # including gripper clamp and mimic, rather than just within a tolerance.
        self.assertEqual(reference,actual)
        self.assertTrue(controls_equal(reference,actual))
        altered = deepcopy(actual)
        altered[0][0]['arm0']['position'][0] += 1e-9
        self.assertFalse(controls_equal(reference,altered))
        for before,after in zip(originals,tensors):
            self.assertTrue(torch.equal(before,after))
        # Sparse controls must not require joints for an absent arm or gripper.
        sparse = {robots[0].gripper_name: controls[0][robots[0].gripper_name]}
        sparse_snapshot = snapshot_control_positions(manager,[0],[sparse])
        self.assertEqual(expand(env,sparse,0),expand(env,sparse,0,snapshot=sparse_snapshot[0]))
        self.assertEqual(len(sparse_snapshot[0]),1)
        env.obs_manager.collect_interval = 0
        self.assertEqual(expand(env,controls[0],0),expand(env,controls[0],0,snapshot=snapshots[0]))


if __name__ == '__main__':
    unittest.main()
