from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

from robodojo_runtime import bridge
from robodojo_runtime.native_button_rebind import apply, plan, snapshot


def layout():
    rows=[]
    for i, model in enumerate((2,2,3)):
        rows.append({'category':'SpringButton','category_idx':model,'label':f'button{i}',
                     'physics':{'type':'articulation','mass':.1},'visual':{},'scale':[1.,1.,1.],
                     'default_pos':[i,0.,1.],'default_ori':[1.,0.,0.,0.]})
    return {'Articulation':{'SpringButton':rows}}


def fixture():
    original=layout()
    for i, record in enumerate(original['Articulation']['SpringButton']):
        record.update(inst_name=f'button-{i}',prim_path=f'/World/envs/env_0/button-{i}')
    registry={r['inst_name']:SimpleNamespace(usd_prim_path=r['prim_path'])
              for r in original['Articulation']['SpringButton']}
    return original,layout(),registry


def test_label_specific_binding_preserves_both_model_two_actors_with_reordered_records():
    old,new,registry=fixture();rows=new['Articulation']['SpringButton'];rows.reverse()
    rows[0]['default_pos']=[4.,5.,6.]
    paths,bindings=plan(old,new,registry)
    assert [name for _,name in paths['SpringButton']]==['button-2','button-1','button-0']
    expanded=deepcopy(new)
    for row,(path,name) in zip(expanded['Articulation']['SpringButton'],paths['SpringButton']):
        row.update(prim_path=path,inst_name=name)
    apply(bindings,expanded)
    assert registry['button-2'].default_pos==[4.,5.,6.]
    assert registry['button-0'].instance_config['label']=='button0'
    assert registry['button-1'].instance_config['label']=='button1'


@pytest.mark.parametrize('case',['missing','duplicate_label','wrong_model','wrong_mass','bad_pose','zero_quaternion',
                                  'extra_registry','wrong_path'])
def test_inconsistent_layout_or_registry_fails_without_mutating_wrappers(case):
    old,new,registry=fixture();rows=new['Articulation']['SpringButton']
    if case=='missing':rows.pop()
    if case=='duplicate_label':rows[1]['label']='button0'
    if case=='wrong_model':rows[0]['category_idx']=3
    if case=='wrong_mass':rows[0]['physics']['mass']=.2
    if case=='bad_pose':rows[0]['default_pos']=[float('nan'),0,0]
    if case=='zero_quaternion':rows[0]['default_ori']=[0,0,0,0]
    if case=='extra_registry':registry['unexpected']=object()
    if case=='wrong_path':registry['button-2'].usd_prim_path='/wrong'
    with pytest.raises(ValueError):plan(old,new,registry)
    assert all(not hasattr(o,'instance_config') for o in registry.values())


def test_apply_revalidates_all_paths_before_any_mutation():
    old,new,registry=fixture();paths,bindings=plan(old,new,registry)
    for row,(path,name) in zip(new['Articulation']['SpringButton'],paths['SpringButton']):
        row.update(prim_path=path,inst_name=name)
    new['Articulation']['SpringButton'][-1]['prim_path']='/wrong'
    with pytest.raises(ValueError):apply(bindings,new)
    assert all(not hasattr(o,'instance_config') for o in registry.values())


def test_flag_is_task_scoped_and_opt_in():
    config={'native_benchmark_episode_stream':True,'random':True,'layout_rng_seed':1,
            'task_name':'press_by_number','native_benchmark_button_rebind':True}
    assert bridge._native_benchmark_stream(config,1) is not None
    for changes,lanes in (({'task_name':'make_toast'},1),({'native_benchmark_episode_stream':False},1),
                          ({'native_benchmark_button_rebind':'yes'},1),({},2)):
        with pytest.raises(ValueError,match='native_benchmark_button_rebind'):
            bridge._native_benchmark_stream(config | changes,lanes)
    assert bridge._native_benchmark_stream(config | {'native_benchmark_button_readback':False},1) is not None
    with pytest.raises(ValueError,match='native_benchmark_button_readback'):
        bridge._native_benchmark_stream(config | {'native_benchmark_button_readback':'false'},1)
    with pytest.raises(ValueError,match='native_benchmark_button_readback'):
        bridge._native_benchmark_stream(config | {'native_benchmark_button_rebind':False,
                                                  'native_benchmark_button_readback':False},1)


def test_formal_benchmark_disables_joint_observer_but_reports_binding():
    native=bridge.NativeEnv.__new__(bridge.NativeEnv)
    native._native_benchmark_rng=object();native._native_benchmark_usable=True
    native._native_benchmark_episode={'layout_id':1,'sim_seed':2};native._native_benchmark_attempts=[]
    native.task_config={'task_name':'press_by_number','native_benchmark_button_rebind':True,
                        'native_benchmark_button_readback':False}
    native.env=SimpleNamespace(num_envs=1,step_lim=700,take_action_cnt=[0],sim=None)
    topology,=native.world_topology()
    assert topology['native_articulation_binding']=='press-existing-buttons-v1'
    assert 'native_articulation_snapshot' not in topology and 'native_articulation_retry_snapshots' not in topology


def test_snapshot_reads_three_distinct_actors_without_stepping():
    sim=SimpleNamespace(current_time_step_index=900)
    actors={}
    for i in range(3):
        actors[f'button{i}']=SimpleNamespace(usd_prim_path=f'/button{i}',default_pos=[i,0.,1.],
            default_ori=[1.,0.,0.,0.],initial_joint_positions=np.array([.2]),
            get_local_pose=lambda:(np.array([0.,0.,1.]),np.array([1.,0.,0.,0.])),
            get_joint_positions=lambda:np.array([.1]),get_joint_velocities=lambda:np.array([0.]))
    manager=SimpleNamespace(get_instance_name=lambda lane,label:label,get_scene_object=lambda lane,name:actors[name])
    env=SimpleNamespace(scene_manager=SimpleNamespace(layout_manager=manager),sim=SimpleNamespace(sim=sim))
    result=snapshot(env)
    assert result['physics_tick']==900 and set(result['actors'])==set(actors)
    actors['button2'].get_joint_positions=lambda:(setattr(sim,'current_time_step_index',901) or np.array([0.]))
    with pytest.raises(ValueError,match='advanced'):snapshot(env)


def test_real_source_reload_uses_the_existing_three_paths():
    import ast
    from pathlib import Path
    path=Path(__file__).resolve().parents[1]/'robodojo_runtime/_source/env/scene_manager/scene_manager.py'
    tree=ast.parse(path.read_text());cls=next(x for x in tree.body if isinstance(x,ast.ClassDef) and x.name=='SceneManager')
    method=next(x for x in cls.body if isinstance(x,ast.FunctionDef) and x.name=='reload_env_scene')
    tree=ast.Module(body=[ast.ClassDef(name='Scene',bases=[],keywords=[],body=[method],decorator_list=[])],type_ignores=[])
    scope={'List':list};exec(compile(ast.fix_missing_locations(tree),str(path),'exec'),scope)
    old,new,registry=fixture()
    class Manager:
        saved_layouts=[new]
        def load_saved_layout(self,env_id,*,articulation_paths):
            expanded=deepcopy(new)
            for row,(prim,name) in zip(expanded['Articulation']['SpringButton'],articulation_paths['SpringButton']):
                row.update(prim_path=prim,inst_name=name)
            return expanded
    class Scene(scope['Scene']):
        setup_scene=False;_native_benchmark_button_rebind=True;device=SimpleNamespace(type='cpu')
        layout_manager=Manager();config={'env0':old};_articulation_objects=[registry]
        def reload_lights(self,i):pass
        def reload_ground(self,i):pass
        def reload_room(self,i):pass
        def reload_table(self,i):pass
        def relocate_stale_objects(self,i,types):pass
        def clear_scene_objects(self,i,exclude_types):pass
        def spawn_scene_objects(self,i,exclude_types):pass
    scene=Scene();scene.reload_env_scene(0)
    assert [r['inst_name'] for r in scene.config['env0']['Articulation']['SpringButton']]==list(registry)
    assert {o.instance_config['label'] for o in registry.values()}=={'button0','button1','button2'}
