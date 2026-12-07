"""Test the GPU fixture's prim-path contract without importing Isaac Sim."""
import ast
from pathlib import Path
from types import SimpleNamespace


ROOT = Path(__file__).resolve().parents[1]


def compile_function(path, name, class_name=None):
    tree = ast.parse(path.read_text())
    scope = tree.body if class_name is None else next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == class_name).body
    function = next(n for n in scope if isinstance(n, ast.FunctionDef) and n.name == name)
    module = ast.fix_missing_locations(ast.Module(body=[function], type_ignores=[]))
    namespace = {}
    exec(compile(module, str(path), 'exec'), namespace)
    return namespace[name]


def test_fixture_paths_satisfy_articulation_env_id_contract():
    path_for = compile_function(ROOT / 'tests/fixtures/gpu_parked_gravity_fixture.py', 'fixture_prim_path')
    extract = compile_function(ROOT / 'robodojo_runtime/_source/env/scene_manager/objects/articulation.py',
                               '_extract_env_id_from_prim_path', 'ArticulationObject')
    paths = [path_for(i, name) for i, name in enumerate(('candidate', 'control', 'peer'))]
    assert len(set(paths)) == 3
    assert [extract(SimpleNamespace(_prim_path=path)) for path in paths] == [0, 1, 2]
