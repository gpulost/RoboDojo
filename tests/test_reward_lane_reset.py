from copy import deepcopy
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "robodojo_runtime" / "_source"))
from env.reward_manager.reward_manager import RewardManager


def test_selected_reward_reset_and_registration_preserve_peers():
    reward = RewardManager(4)
    reward.check([("old", {})])
    reward.score([["old"]], [10])
    reward.func_parser.pre_state = [{"lane": i} for i in range(4)]
    reward._gated_score_lst = [1, 2, 3, 4]
    peer_check = deepcopy(reward.check_list[0])
    peer_score = deepcopy(reward.score_list[0])

    reward.reset_selected([3, 1])
    with reward.registration_lanes([3, 1]):
        reward.check([("new", {})])
        reward.score([["new"]], [20])

    assert reward.check_list[0] == peer_check
    assert reward.score_list[0] == peer_score
    assert reward.check_list[1] == [[("new", {})]]
    assert reward.check_list[3] == [[("new", {})]]
    assert reward.func_parser.pre_state == [{"lane": 0}, {}, {"lane": 2}, {}]
    assert reward._gated_score_lst == [1, 0, 3, 0]
    reward.check([("after", {})])
    assert all(row[-1] == [("after", {})] for row in reward.check_list)


def test_selected_initial_state_only_changes_selected_lanes():
    reward = RewardManager(4)
    parser = reward.func_parser
    parser.env = SimpleNamespace(success=[True] * 4)
    parser.layout_manager = SimpleNamespace(
        get_layout_records=lambda lane, kind: [{"inst_name": f"obj{lane}"}] if kind == "Rigid" else [],
        get_instance_pose=lambda inst_name, env_idx: (np.array([env_idx, 0, 0]), np.array([1, 0, 0, 0])),
    )
    parser.robot_manager = SimpleNamespace(
        robot_list=[SimpleNamespace(arm_name="arm")],
        get_real_endpose=lambda robot, env_idx_list: {i: [i] for i in env_idx_list},
    )
    parser.pre_state = [{"original": i} for i in range(4)]
    reward.reset_selected([3, 1])
    reward.init_state(iter([3, 1]))
    assert parser.pre_state[0] == {"original": 0}
    assert parser.pre_state[2] == {"original": 2}
    np.testing.assert_array_equal(parser.pre_state[3]["obj3"]["pose"], [3, 0, 0, 1, 0, 0, 0])
    assert parser.robot_origin_endpose[1]["arm"] == [1]
    assert parser.robot_origin_endpose[0] == {}


def test_registration_scope_restores_after_exception():
    reward = RewardManager(2)
    with pytest.raises(RuntimeError):
        with reward.registration_lanes([1]):
            raise RuntimeError("failed")
    reward.check([("all", {})])
    assert all(row == [[("all", {})]] for row in reward.check_list)
    with pytest.raises(IndexError):
        reward.reset_selected([1, 1])
    with reward.registration_lanes([1]):
        with pytest.raises(ValueError):
            reward.check_single_env(0, [("not-selected", {})])


def test_reward_evaluation_consumes_selected_final_checks_only():
    reward = RewardManager(4)
    reward.func_parser.env = SimpleNamespace(success=[True] * 4)
    reward.check_once = lambda check, env_idx: True
    reward.final_check([("final", {})])
    reward._gated_score_lst = [10, 20, 30, 40]

    assert reward.get_reward(env_idx_list=[3, 1]) == [0.0, 1.0, 0.0, 1.0]
    assert reward.final_check_list == [[[("final", {})]], [], [[("final", {})]], []]
    assert reward._gated_score_lst == [10, 0, 30, 0]
    assert reward.get_reward() == [1.0] * 4


def test_repeats_and_metadata_queries_skip_unselected_lanes():
    reward = RewardManager(3)
    parser = reward.func_parser
    parser.env = SimpleNamespace(success=[True] * 3)
    visited = []

    def instance(env_idx, label):
        visited.append(env_idx)
        return label

    parser.layout_manager = SimpleNamespace(
        get_instance_name=instance,
        get_instance_metadata=lambda inst_name, env_idx: {"model_id": env_idx + 1},
        get_labels_by_prefix=lambda prefix, env_idx: [f"{prefix}{env_idx}"],
        get_instance_pose=lambda label, env_idx: ([env_idx, 0, 0], [1, 0, 0, 0]),
    )
    with reward.registration_lanes([2, 1]):
        counts, = parser.get_label_cat_index(["button"])
        assert counts == [None, 2, 3]
        assert parser.get_label_by_prefix("target") == [[], ["target1"], ["target2"]]
        assert parser.get_label_pose("target")[0] == [[], [1, 0, 0], [2, 0, 0]]
        reward.repeat([["button"]], counts)
    assert visited == [2, 1]
    assert list(map(len, reward.check_list)) == [0, 2, 3]


def test_reward_evaluation_leaves_shared_registration_arguments_unchanged():
    reward = RewardManager(2)
    reward.func_parser.probe = lambda args: args["env_idx"]
    check = ("probe", {})
    reward.check([check])
    assert reward.call_func_parser(check, 1) == 1
    assert reward.check_list[0] == [[("probe", {})]]


def test_in_line_evaluates_all_block_poses_in_one_lane():
    reward = RewardManager(3)
    positions = {"a": [0., 0., 0.], "b": [1., 0., 0.], "c": [2., 0., 0.]}
    def lookup(inst_name, env_idx):
        assert env_idx == 2
        return positions[inst_name], [1., 0., 0., 0.]

    reward.func_parser.layout_manager = SimpleNamespace(
        get_instance_name=lambda label, env_idx: label, get_instance_pose=lookup,
    )
    check = reward.is_in_line(["a", "b", "c"], threshold=0.01, is_align=True, align_threshold=10)
    assert reward.call_func_parser(check, 2) == 1.0
    positions["b"][1] = 1.0
    assert reward.call_func_parser(check, 2) == 0.0
