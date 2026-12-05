"""CPU-only validation of dataset directory seed semantics."""
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from robodojo_runtime import VENDORED_SOURCE_ROOT


@pytest.fixture
def manager_type(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "env.global_configs", SimpleNamespace(ASSETS_PATH=str(tmp_path), BENCHMARK="RoboDojo"))
    monkeypatch.setitem(sys.modules, "utils.load_file", SimpleNamespace(load_json=lambda p: json.loads(Path(p).read_text())))
    path = VENDORED_SOURCE_ROOT / "env/seed_manager/seed_manager.py"
    spec = importlib.util.spec_from_file_location("private_eval_seed_manager", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.SeedManager


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_layout_seed_selects_exact_directory(manager_type, tmp_path, seed):
    base = tmp_path / "Eval_Layout/RoboDojo/arx_x5"
    for i in range(3):
        directory = base / str(i)
        directory.mkdir(parents=True)
        (directory / "task_0.json").write_text(json.dumps({"eval_seed": i}))
    m = manager_type({"task_name": "task", "config_name": "arx_x5", "num_envs": 2, "seed": seed})
    m.init_eval()
    assert m.eval_seed == seed
    assert m.get_seed_scene_info(0) == {"eval_seed": seed}


def test_default_seed_zero_and_missing_assets_are_explicit(manager_type, tmp_path):
    base = tmp_path / "Eval_Layout/RoboDojo/arx_x5"
    (base / "0").mkdir(parents=True)
    (base / "0/task_0.json").write_text('{}')
    config = {"task_name": "task", "config_name": "arx_x5", "num_envs": 2}
    m = manager_type(config)
    m.init_eval()
    assert m.eval_seed == 0 and m.get_seed_scene_info(0) == {}
    with pytest.raises(FileNotFoundError, match=r"eval_seed=1"):
        manager_type({**config, "seed": 1}).init_eval()
    (base / "1").mkdir()
    with pytest.raises(FileNotFoundError, match=r"No RoboDojo layouts.*eval_seed=1"):
        manager_type({**config, "seed": 1}).init_eval()
