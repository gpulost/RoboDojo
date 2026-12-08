from copy import deepcopy
from types import SimpleNamespace

import pytest

from robodojo_runtime import bridge
from robodojo_runtime.native_laptop_rebind import apply, plan


def record():
    return {"category": "laptop", "category_idx": 0,
            "scale": [1., 1., 1.], "physics": {"type": "articulation", "mass": 0.1},
            "visual": {}, "default_pos": [0., 1., 2.], "default_ori": [1., 0., 0., 0.]}


def example():
    old = record() | {"inst_name": "laptop_0_7", "prim_path": "/World/envs/env_0/articulation/laptop/laptop_0_7"}
    obj = SimpleNamespace(usd_prim_path=old['prim_path'])
    return {"Articulation": {"laptop": [old]}}, {"Articulation": {"laptop": [record()]}}, {old['inst_name']: obj}


def test_same_laptop_is_bound_to_existing_path_and_new_pose():
    previous, current, registry = example()
    current['Articulation']['laptop'][0]['default_pos'] = [3., 4., 5.]
    paths, obj = plan(previous, current, registry)
    prior = previous['Articulation']['laptop'][0]
    assert paths == {'laptop': [(prior['prim_path'], prior['inst_name'])]}
    assert not hasattr(obj, 'instance_config')
    expanded = deepcopy(current)
    expanded['Articulation']['laptop'][0].update(prim_path=prior['prim_path'], inst_name=prior['inst_name'])
    apply(obj, expanded)
    assert obj.instance_config == expanded['Articulation']['laptop'][0]
    assert obj.default_pos == [3., 4., 5.]


@pytest.mark.parametrize('case', ['different_model', 'different_mass', 'different_visual', 'different_scale',
                                  'missing', 'extra', 'wrong_path', 'bad_pose', 'zero_quaternion', 'unknown_actor'])
def test_mismatched_candidates_fail_without_mutation(case):
    previous, current, registry = example()
    new = current['Articulation']['laptop'][0]
    obj = next(iter(registry.values()))
    if case == 'different_model': new['category_idx'] = 1
    if case == 'different_mass': new['physics']['mass'] = 0.2
    if case == 'different_visual': new['visual']['visible'] = False
    if case == 'different_scale': new['scale'] = [1., 1., 2.]
    if case == 'missing': current['Articulation']['laptop'] = []
    if case == 'extra': current['Articulation']['laptop'].append(deepcopy(new))
    if case == 'wrong_path': obj.usd_prim_path = '/bad'
    if case == 'bad_pose': new['default_pos'] = [float('nan'), 1., 2.]
    if case == 'zero_quaternion': new['default_ori'] = [0., 0., 0., 0.]
    if case == 'unknown_actor': registry['other'] = object()
    with pytest.raises(ValueError):
        plan(previous, current, registry)
    assert not hasattr(obj, 'instance_config')


def test_apply_rejects_wrong_expanded_path():
    previous, current, registry = example()
    _, obj = plan(previous, current, registry)
    current['Articulation']['laptop'][0]['prim_path'] = '/bad'
    with pytest.raises(ValueError): apply(obj, current)
    assert not hasattr(obj, 'instance_config')


def test_flag_is_strictly_opt_in_and_task_scoped():
    cfg = {'native_benchmark_episode_stream': True, 'random': True, 'layout_rng_seed': 1,
           'task_name': 'store_laptop_and_headphones', 'native_benchmark_laptop_rebind': True}
    assert bridge._native_benchmark_stream(cfg, 1) is not None
    for changes, lanes in [({'task_name': 'make_toast'}, 1), ({'native_benchmark_episode_stream': False}, 1),
                           ({'native_benchmark_laptop_rebind': 'yes'}, 1), ({}, 2)]:
        with pytest.raises(ValueError, match='native_benchmark_laptop_rebind'):
            bridge._native_benchmark_stream(cfg | changes, lanes)


def test_source_reload_and_layout_methods_bind_second_layout():
    """Exercise the actual two source methods with a minimal CPU scene double."""
    import ast
    from pathlib import Path

    def extract(path, cls_name, names, namespace):
        tree = ast.parse(path.read_text())
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == cls_name)
        body = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in names]
        assert {n.name for n in body} == set(names)
        tree = ast.Module(body=[ast.ClassDef(name='Extracted', bases=[], keywords=[], body=body,
                                           decorator_list=[])], type_ignores=[])
        exec(compile(ast.fix_missing_locations(tree), str(path), 'exec'), namespace)
        return namespace['Extracted']

    root = Path(__file__).resolve().parents[1] / 'robodojo_runtime/_source/env/scene_manager'
    namespace = {'deepcopy': deepcopy, 'OBJECT_CONFIG_TYPES': {'Articulation'}, 'OBJECTS_PATH': '/fixture/assets',
                 'is_prim_path_valid': lambda path: False, 'DictConfig': type('DictConfig', (), {}),
                 'OmegaConf': SimpleNamespace(to_container=lambda x, resolve: x), 'resolve_path': lambda x: x,
                 'load_object_metadata': lambda *args: {}, 'load_desc_info': lambda *args: None}
    Layout = extract(root/'layout_manager.py', 'LayoutManager',
                     {'load_saved_layout', '_generate_object_paths', '_get_next_object_id'}, namespace)

    class Records:
        def __init__(self): self.layout_records_by_env = [[]]; self.metadata_by_env = [{}]
        def clear_env(self, index): self.layout_records_by_env[index].clear(); self.metadata_by_env[index].clear()
        def add_instance(self, index, value, metadata):
            self.layout_records_by_env[index].append(value)
            self.metadata_by_env[index][value['inst_name']] = metadata

    class Manager(Layout):
        def __init__(self):
            self.saved_layouts = [None]; self.env_roots = ['/World/envs/env_0']; self._object_id_counters = 0
            self.object_records_by_type = {'Articulation': Records()}; self.instance_type_by_env = [{}]
        def _set_env_seed(self, index): pass
        def clear_layout_state(self, indices):
            self.object_records_by_type['Articulation'].clear_env(0); self.instance_type_by_env[0].clear()
        def get_saved_object_usd_path(self, *args): return '/fixture/asset.usdz'
        def cluttered_generator_init(self, index): pass

    Scene = extract(root/'scene_manager.py', 'SceneManager', {'reload_env_scene'}, {'List': list})
    class MockScene(Scene):
        def __init__(self, manager, previous, registry):
            self.layout_manager = manager; self.config = {'env0': previous}; self._articulation_objects = [registry]
            self._native_benchmark_laptop_rebind = True; self.setup_scene = False
            self.device = SimpleNamespace(type='cpu'); self.calls = []
        def reload_lights(self, i): self.calls.append('lights')
        def reload_ground(self, i): self.calls.append('ground')
        def reload_room(self, i): self.calls.append('room')
        def reload_table(self, i): self.calls.append('table')
        def relocate_stale_objects(self, i, types): self.calls.append(('relocate', types))
        def clear_scene_objects(self, i, exclude_types): self.calls.append(('clear', exclude_types))
        def spawn_scene_objects(self, i, exclude_types): self.calls.append(('spawn', exclude_types))

    manager = Manager(); manager.saved_layouts[0] = {'Articulation': {'laptop': [record()]}}
    previous = manager.load_saved_layout(0)
    old = previous['Articulation']['laptop'][0]
    obj = SimpleNamespace(usd_prim_path=old['prim_path'])
    manager.saved_layouts[0] = {'Articulation': {'laptop': [record() | {'default_pos': [3., 4., 5.]}]}}
    scene = MockScene(manager, previous, {old['inst_name']: obj})
    scene.reload_env_scene(0)
    new = manager.object_records_by_type['Articulation'].layout_records_by_env[0][0]
    assert (new['inst_name'], new['prim_path']) == (old['inst_name'], old['prim_path'])
    assert manager.instance_type_by_env[0][old['inst_name']] == 'articulation'
    assert scene._articulation_objects[0][new['inst_name']] is obj
    assert obj.default_pos == [3., 4., 5.]
    assert scene.calls[-3:] == [('relocate', ['articulation']), ('clear', ['articulation']),
                                ('spawn', ['articulation'])]


def test_real_task_reset_retains_300_steps_and_reloads():
    import ast
    from pathlib import Path
    path = Path(__file__).resolve().parents[1] / 'robodojo_runtime/_source/env/environment/task_env.py'
    tree = ast.parse(path.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'TaskEnv')
    method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == 'reset')
    code = ast.Module(body=[ast.ClassDef(name='Task', bases=[ast.Name(id='Base', ctx=ast.Load())],
                         keywords=[], body=[method], decorator_list=[])], type_ignores=[])
    class Base:
        def reset(self, seed=None, options=None): self.calls.append(('base', seed, options))
    scope = {'Base': Base, 'Any': object}
    exec(compile(ast.fix_missing_locations(code), str(path), 'exec'), scope)
    task = scope['Task'](); task.calls = []; task.steps = 0
    task.scene_manager = SimpleNamespace(reload_scene=lambda: task.calls.append('scene'))
    task.robot_manager = SimpleNamespace(reset=lambda: task.calls.append('robot'))
    task.camera_manager = SimpleNamespace(reset=lambda: task.calls.append('camera'))
    task.capture_manager = SimpleNamespace(reset=lambda: task.calls.append('capture'))
    def sim_step(render):
        assert render is False
        task.steps += 1
    task.sim_step = sim_step
    task.reset(seed=37, options={'test': 1})
    assert task.steps == 300
    assert task.calls == [('base', 37, {'test': 1}), 'scene', 'robot', 'camera', 'capture']


def test_snapshot_reads_finite_laptop_without_advancing_tick():
    import numpy as np
    from robodojo_runtime.native_laptop_rebind import snapshot
    sim = SimpleNamespace(current_time_step_index=900)
    obj = SimpleNamespace(usd_prim_path='/laptop', default_pos=[0., 1., 2.], default_ori=[1., 0., 0., 0.],
                          initial_joint_positions=np.array([0.2]),
                          get_local_pose=lambda: (np.array([0., 1., 2.]), np.array([1., 0., 0., 0.])),
                          get_joint_positions=lambda: np.array([0.1]), get_joint_velocities=lambda: np.array([0.]))
    manager = SimpleNamespace(get_instance_name=lambda lane, label: 'laptop', get_scene_object=lambda lane, name: obj)
    env = SimpleNamespace(scene_manager=SimpleNamespace(layout_manager=manager), sim=SimpleNamespace(sim=sim))
    result = snapshot(env)
    assert result['physics_tick'] == 900 and result['joint_pos'] == [0.1] and result['prim_path'] == '/laptop'
    obj.get_joint_positions = lambda: np.array([float('nan')])
    with pytest.raises(ValueError): snapshot(env)
    obj.get_joint_positions = lambda: (setattr(sim, 'current_time_step_index', 901) or np.array([0.]))
    with pytest.raises(ValueError, match='advanced'): snapshot(env)


def test_laptop_rebind_rejects_random_task_and_scopes_readback():
    cfg = {'native_benchmark_episode_stream': True, 'random': True, 'layout_rng_seed': 1,
           'task_name': 'store_laptop_and_headphones', 'native_benchmark_laptop_rebind': True}
    assert bridge._native_benchmark_stream(cfg | {'native_benchmark_laptop_readback': False}, 1) is not None
    with pytest.raises(ValueError, match='native_benchmark_laptop_rebind'):
        bridge._native_benchmark_stream(cfg | {'task_name': 'store_laptop_and_headphones_random'}, 1)
    for changes in ({'native_benchmark_laptop_readback': 'false'},
                    {'native_benchmark_laptop_rebind': False, 'native_benchmark_laptop_readback': False}):
        with pytest.raises(ValueError, match='native_benchmark_laptop_readback'):
            bridge._native_benchmark_stream(cfg | changes, 1)


def test_laptop_binding_is_reported_without_diagnostic_reads():
    native = bridge.NativeEnv.__new__(bridge.NativeEnv)
    native._native_benchmark_rng=object(); native._native_benchmark_usable=True
    native._native_benchmark_episode={'layout_id': 1, 'sim_seed': 2}; native._native_benchmark_attempts=[]
    native.task_config={'task_name':'store_laptop_and_headphones','native_benchmark_laptop_rebind':True,
                        'native_benchmark_laptop_readback':False}
    native.env=SimpleNamespace(num_envs=1,step_lim=800,take_action_cnt=[0],sim=None)
    topology,=native.world_topology()
    assert topology['native_articulation_binding']=='store-existing-laptop-v1'
    assert 'native_articulation_snapshot' not in topology and 'native_articulation_retry_snapshots' not in topology
