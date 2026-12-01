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
