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
