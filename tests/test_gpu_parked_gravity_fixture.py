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


def test_pending_evidence_precedes_the_shutdown_call():
    tree = ast.parse((ROOT / 'tests/fixtures/gpu_parked_gravity_fixture.py').read_text())
    main = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'main')
    calls = [n for n in ast.walk(main) if isinstance(n, ast.Call)]
    close, = [n for n in calls if isinstance(n.func, ast.Attribute) and n.func.attr == 'close'
              and isinstance(n.func.value, ast.Name) and n.func.value.id == 'app']
    output, = [n for n in calls if isinstance(n.func, ast.Attribute) and n.func.attr == 'write_text' and isinstance(n.func.value, ast.Attribute)
               and n.func.value.attr == 'output']
    assert output.lineno < close.lineno
    assert any(isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == 'diagnostic'
               and n.args and isinstance(n.args[0], ast.Constant) and n.args[0].value == 'physics_assertions_passed'
               and output.lineno < n.lineno < close.lineno for n in calls)
    assert any(isinstance(n.func, ast.Attribute) and n.func.attr == '_exit' and isinstance(n.func.value, ast.Name)
               and n.func.value.id == 'os' and len(n.args) == 1 and isinstance(n.args[0], ast.Constant)
               and n.args[0].value == 1 for n in calls)
