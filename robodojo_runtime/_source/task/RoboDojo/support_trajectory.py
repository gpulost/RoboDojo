import numpy as np


def support_controls(joint_path):
    """Decode a recorded support-arm trajectory for RobotManager's replay API."""
    steps = [step for action in joint_path for step in action]
    controls = {}
    for actor, key in (("arm", "support_arm0_joint_state"), ("eef", "support_ee0_joint_state")):
        controls[actor] = {
            "status": "Success",
            "position": np.asarray([step[key]["position"] for step in steps], dtype=np.float32),
            "velocity": np.asarray([step[key]["velocity"] for step in steps], dtype=np.float32),
        }
    return controls
