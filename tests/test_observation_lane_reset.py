from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "robodojo_runtime" / "_source"))
from env.description_manager.desc_manager import DescManager
from env.observation_manager.obs_manager import ObsManager


def test_selected_description_reset_leaves_peer_instructions_unchanged():
    descriptions = DescManager(4, {"task": 1}, "task")
    descriptions.templates = [[f"new lane {i}"] for i in range(4)]
    descriptions.instruction = [[f"old lane {i}"] for i in range(4)]
    descriptions.layout_manager = SimpleNamespace(get_label_descriptions=lambda **kwargs: [])
    observations = object.__new__(ObsManager)
    observations.desc_manager = descriptions
    observations.instruction = [f"old lane {i}" for i in range(4)]

    observations.reset_selected([3, 1])

    assert observations.instruction == ["old lane 0", "new lane 1", "old lane 2", "new lane 3"]
    assert descriptions.instruction[0] == ["old lane 0"]
    assert descriptions.instruction[2] == ["old lane 2"]
    with pytest.raises(IndexError):
        observations.reset_selected([1, 1])


def test_dynamic_instruction_uses_rebound_layout_and_leaves_rng_and_peers_untouched():
    import numpy as np
    from env.reward_manager.reward_manager import RewardManager

    descriptions = DescManager(3, {"seen": 1}, "seen", seeds_per_env=[10, 11, 12])
    layout = SimpleNamespace(get_label_descriptions=lambda label, env_idx: [f"object{env_idx}"])
    env = SimpleNamespace(scene_manager=SimpleNamespace(layout_manager=layout), reward_manager=RewardManager(3))
    def instruction(env_idx):
        assert env.reward_manager.registration_indices == [env_idx]
        return ["updated <target>"]
    env.gen_instruction = instruction
    observations = object.__new__(ObsManager)
    observations.env = env
    observations.desc_manager = descriptions
    observations.initialize_instruction(defer_templates=True)
    before = np.random.get_state()
    assert observations.sample_lane_instruction(2, 903) == "updated object2"
    after = np.random.get_state()
    np.testing.assert_array_equal(before[1], after[1])
    assert before[2:] == after[2:]
    assert descriptions.templates == [None, None, ["updated <target>"]]
    assert descriptions.instruction[:2] == [[], []]
