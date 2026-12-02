"""Snapshot shared-world control state at one physics boundary.

This helper is opt-in and for the vendored RobotManager's raw joint-position
getters only. It performs no simulation steps or control writes.
"""
import numpy as np


def snapshot_control_positions(manager, env_indices, controls):
    """Return exact per-lane arm and gripper values from one read per robot."""
    result = {index: {} for index in env_indices}
    for robot in manager.robot_list:
        if robot.type != "target":
            continue
        arm_key = manager.process_name(robot.arm_name)
        gripper_key = manager.process_name(robot.gripper_name)
        needed = [(index, arm_key in control,
                   gripper_key in control and robot.ee_type == "gripper")
                  for index, control in zip(env_indices, controls)]
        if not any(arm or gripper for _, arm, gripper in needed):
            continue
        # Match get_joint/get_end_effector_real_val: both clone the same raw
        # position tensor, then index arm_joint_indices/gripper_joint_indices.
        key = manager.robot_key[manager.robot_list.index(robot)]
        positions = np.array(key.data.joint_pos.clone().cpu())
        for index, arm, gripper in needed:
            if arm:
                result[index][(id(robot), "arm")] = np.array(positions[index][robot.arm_joint_indices])
            if gripper:
                result[index][(id(robot), "gripper")] = np.array(
                    positions[index][robot.gripper_joint_indices]
                )
    return result


def controls_equal(left, right):
    """Compare nested controls exactly, including numpy scalar/array values."""
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(controls_equal(left[k], right[k]) for k in left)
    if isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)):
        return len(left) == len(right) and all(controls_equal(a, b) for a, b in zip(left, right))
    return bool(np.array_equal(left, right))
