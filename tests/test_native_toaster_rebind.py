from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

from robodojo_runtime import bridge
from robodojo_runtime.native_toaster_rebind import apply, plan, snapshot


def record(model=4):
    return {'category':'toaster','category_idx':model,'label':'toaster',
            'physics':{'type':'articulation','mass':.1},'visual':{},'scale':[1,1,1],
            'default_pos':[0.,1.,2.],'default_ori':[1.,0.,0.,0.]}


def fixture(model=4):
    old=record(model)|{'inst_name':'toaster-0','prim_path':'/World/envs/env_0/articulation/toaster/toaster-0'}
    obj=SimpleNamespace(usd_prim_path=old['prim_path'])
    return {'Articulation':{'toaster':[old]}},{'Articulation':{'toaster':[record(model)]}},{old['inst_name']:obj}


def test_same_model_reuses_exact_resident_wrapper():
    old,new,registry=fixture();new['Articulation']['toaster'][0]['default_pos']=[3.,4.,5.]
    paths,obj=plan(old,new,registry,'make_toast_random')
    assert paths=={'toaster':[(obj.usd_prim_path,'toaster-0')]}
    expanded=deepcopy(new);expanded['Articulation']['toaster'][0].update(prim_path=obj.usd_prim_path,inst_name='toaster-0')
    apply(obj,expanded,'make_toast_random')
    assert obj.default_pos==[3.,4.,5.] and obj.instance_config['category_idx']==4


@pytest.mark.parametrize('case',['different_model','wrong_task_model','different_mass','bad_pose','zero_quaternion',
                                  'extra','wrong_path','wrong_label','bad_registry'])
def test_changed_model_or_invalid_identity_fails_before_mutation(case):
    old,new,registry=fixture();row=new['Articulation']['toaster'][0];obj=registry['toaster-0'];task='make_toast_random'
    if case=='different_model':row['category_idx']=2
    if case=='wrong_task_model':task='make_toast'
    if case=='different_mass':row['physics']['mass']=.2
    if case=='bad_pose':row['default_pos']=[float('nan'),1,2]
    if case=='zero_quaternion':row['default_ori']=[0,0,0,0]
    if case=='extra':new['Articulation']['toaster'].append(deepcopy(row))
    if case=='wrong_path':obj.usd_prim_path='/bad'
    if case=='wrong_label':row['label']='other'
    if case=='bad_registry':registry['other']=object()
    with pytest.raises(ValueError):plan(old,new,registry,task)
    assert not hasattr(obj,'instance_config')


def test_scope_flag_is_explicit():
    cfg={'native_benchmark_episode_stream':True,'random':True,'layout_rng_seed':1,
         'task_name':'make_toast_random','native_benchmark_toaster_rebind':True}
    assert bridge._native_benchmark_stream(cfg,1) is not None
    for changed,lanes in (({'task_name':'press_by_number'},1),({'native_benchmark_episode_stream':False},1),
                          ({'native_benchmark_toaster_rebind':'yes'},1),({},2)):
        with pytest.raises(ValueError,match='native_benchmark_toaster_rebind'):
            bridge._native_benchmark_stream(cfg|changed,lanes)


def test_snapshot_is_finite_and_does_not_step():
    sim=SimpleNamespace(current_time_step_index=900)
    obj=SimpleNamespace(usd_prim_path='/toaster',instance_config={'category_idx':4},default_pos=[0.,1.,2.],
         default_ori=[1.,0.,0.,0.],initial_joint_positions=np.array([.2]),
         get_local_pose=lambda:(np.array([0.,1.,2.]),np.array([1.,0.,0.,0.])),
         get_joint_positions=lambda:np.array([.1]),get_joint_velocities=lambda:np.array([0.]))
    manager=SimpleNamespace(get_instance_name=lambda lane,label:'toaster',get_scene_object=lambda lane,name:obj)
    env=SimpleNamespace(scene_manager=SimpleNamespace(layout_manager=manager),sim=SimpleNamespace(sim=sim))
    result=snapshot(env);assert result['model']==4 and result['physics_tick']==900
    obj.get_joint_positions=lambda:(setattr(sim,'current_time_step_index',901) or np.array([0.]))
    with pytest.raises(ValueError,match='advanced'):snapshot(env)
