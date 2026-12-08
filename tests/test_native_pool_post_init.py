import ast
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.mark.parametrize('pool_attr', ['_native_benchmark_toaster_pool', '_native_benchmark_laptop_pool'])
@pytest.mark.parametrize('phase,expected', [('spawned', 'finish'), ('ready', 'repark')])
def test_scene_post_init_initializes_active_then_handles_pool(pool_attr, phase, expected):
    path = Path(__file__).resolve().parents[1]/'robodojo_runtime/_source/env/scene_manager/scene_manager.py'
    tree = ast.parse(path.read_text())
    source = next(item for item in tree.body if isinstance(item, ast.ClassDef) and item.name == 'SceneManager')
    method = next(item for item in source.body if isinstance(item, ast.FunctionDef) and item.name == 'post_init')
    module = ast.Module(body=[ast.ClassDef(name='Scene', bases=[], keywords=[], body=[method], decorator_list=[])],
                        type_ignores=[])
    namespace = {}
    exec(compile(ast.fix_missing_locations(module), str(path), 'exec'), namespace)
    events = []
    scene = namespace['Scene']()
    scene.num_envs = 1
    scene._rigid_and_dynamic_objects = [{}]
    scene._articulation_objects = [{'active': SimpleNamespace(initialize=lambda: events.append('initialize'))}]
    setattr(scene, pool_attr, SimpleNamespace(phase=phase,
            finish_initialization=lambda _: events.append('finish'),
            repark_inactive=lambda _: events.append('repark')))
    scene.post_init()
    assert events == ['initialize', expected]
