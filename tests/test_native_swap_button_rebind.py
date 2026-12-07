from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
from robodojo_runtime import bridge
from robodojo_runtime.native_swap_button_rebind import apply, plan, snapshot


def layout():
    return {'Articulation':{'SpringButton':[{'category':'SpringButton','category_idx':2,'label':'button0',
            'physics':{'type':'articulation','mass':.1,'reset_drive':True},'visual':{},'scale':[1.,1.,1.],
            'default_pos':[0.,-.3,.7652],'default_ori':[1.,0.,0.,0.]}]}}


def fixture():
    old=layout();row=old['Articulation']['SpringButton'][0]
    row.update(inst_name='button-0',prim_path='/World/envs/env_0/articulation/SpringButton/button-0')
    return old,layout(),{'button-0':SimpleNamespace(usd_prim_path=row['prim_path'])}


def test_existing_button_path_and_pose_are_retained():
    old,new,registry=fixture();new['Articulation']['SpringButton'][0]['default_pos']=[1.,2.,3.]
    paths,bindings=plan(old,new,registry);assert paths=={'SpringButton':[(registry['button-0'].usd_prim_path,'button-0')]}
    expanded=deepcopy(new);expanded['Articulation']['SpringButton'][0].update(prim_path=paths['SpringButton'][0][0],inst_name='button-0')
    apply(bindings,expanded);assert registry['button-0'].default_pos==[1.,2.,3.]


@pytest.mark.parametrize('case',['missing','duplicate','model','mass','pose','quaternion','extra','path'])
def test_inconsistent_button_layout_fails_before_mutation(case):
    old,new,registry=fixture();rows=new['Articulation']['SpringButton']
    if case=='missing':rows.clear()
    if case=='duplicate':rows.append(deepcopy(rows[0]))
    if case=='model':rows[0]['category_idx']=3
    if case=='mass':rows[0]['physics']['mass']=.2
    if case=='pose':rows[0]['default_pos']=[float('nan'),0,0]
    if case=='quaternion':rows[0]['default_ori']=[0,0,0,0]
    if case=='extra':registry['extra']=object()
    if case=='path':registry['button-0'].usd_prim_path='/wrong'
    with pytest.raises(ValueError):plan(old,new,registry)
    assert all(not hasattr(x,'instance_config') for x in registry.values())


def test_task_scope_and_observer_gate():
    cfg={'native_benchmark_episode_stream':True,'random':True,'layout_rng_seed':1,
         'task_name':'swap_blocks','native_benchmark_swap_button_rebind':True}
    assert bridge._native_benchmark_stream(cfg|{'native_benchmark_swap_button_readback':False},1) is not None
    for change,lanes in (({'task_name':'press_by_number'},1),({'native_benchmark_episode_stream':False},1),
                         ({'native_benchmark_swap_button_rebind':'yes'},1),({},2)):
        with pytest.raises(ValueError,match='native_benchmark_swap_button_rebind'):bridge._native_benchmark_stream(cfg|change,lanes)
    with pytest.raises(ValueError,match='native_benchmark_swap_button_readback'):
        bridge._native_benchmark_stream(cfg|{'native_benchmark_swap_button_readback':'false'},1)
    native=bridge.NativeEnv.__new__(bridge.NativeEnv);native._native_benchmark_rng=object();native._native_benchmark_usable=True
    native._native_benchmark_episode={'layout_id':1,'sim_seed':2};native._native_benchmark_attempts=[]
    native.task_config=cfg|{'native_benchmark_swap_button_readback':False}
    native.env=SimpleNamespace(num_envs=1,step_lim=700,take_action_cnt=[0],sim=None)
    topology,=native.world_topology();assert topology['native_articulation_binding']=='swap-existing-button-v1'
    assert 'native_articulation_snapshot' not in topology


def test_joint_snapshot_does_not_advance_tick():
    sim=SimpleNamespace(current_time_step_index=9)
    obj=SimpleNamespace(usd_prim_path='/button0',default_pos=[0.,0.,1.],default_ori=[1.,0.,0.,0.],
        initial_joint_positions=np.array([.2]),get_local_pose=lambda:(np.array([0.,0.,1.]),np.array([1.,0.,0.,0.])),
        get_joint_positions=lambda:np.array([.1]),get_joint_velocities=lambda:np.array([0.]))
    manager=SimpleNamespace(get_instance_name=lambda lane,label:'button0',get_scene_object=lambda lane,name:obj)
    env=SimpleNamespace(scene_manager=SimpleNamespace(layout_manager=manager),sim=SimpleNamespace(sim=sim))
    assert snapshot(env)['actors']['button0']['joint_pos']==[.1]
    obj.get_joint_positions=lambda:(setattr(sim,'current_time_step_index',10) or np.array([0.]))
    with pytest.raises(ValueError,match='advanced'):snapshot(env)


def test_real_source_reload_uses_the_single_existing_path():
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
            expanded=deepcopy(new);prim,name=articulation_paths['SpringButton'][0]
            expanded['Articulation']['SpringButton'][0].update(prim_path=prim,inst_name=name)
            return expanded
    class Scene(scope['Scene']):
        setup_scene=False;_native_benchmark_swap_button_rebind=True;device=SimpleNamespace(type='cpu')
        layout_manager=Manager();config={'env0':old};_articulation_objects=[registry]
        def reload_lights(self,i):pass
        def reload_ground(self,i):pass
        def reload_room(self,i):pass
        def reload_table(self,i):pass
        def relocate_stale_objects(self,i,types):pass
        def clear_scene_objects(self,i,exclude_types):pass
        def spawn_scene_objects(self,i,exclude_types):pass
    scene=Scene();scene.reload_env_scene(0)
    assert scene.config['env0']['Articulation']['SpringButton'][0]['inst_name']=='button-0'
    assert registry['button-0'].instance_config['label']=='button0'
