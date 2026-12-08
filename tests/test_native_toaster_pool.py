from copy import deepcopy
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from robodojo_runtime import bridge
from robodojo_runtime.native_toaster_pool import NativeToasterPool


def layout(model):
    return {'Articulation':{'toaster':[{'category':'toaster','category_idx':model,'label':'toaster',
            'physics':{'type':'articulation','mass':.1},'visual':{},'scale':[1,1,1],
            'default_pos':[0.,0.,1.],'default_ori':[1.,0.,0.,0.]}]}}


class Actor:
    def __init__(self,row):
        self.usd_prim_path=row['prim_path'];self.instance_config=row
        self.default_pos=row['default_pos'];self.default_ori=row['default_ori'];self.visual_cfg={}
        self.initial_joint_positions=np.array([0.]);self.env_origin=SimpleNamespace(detach=lambda:SimpleNamespace(
            cpu=lambda:SimpleNamespace(numpy=lambda:np.zeros(3))))
        self.pos=np.asarray(row['default_pos'],dtype=float)
        self.linear=np.array([1.,2.,3.]);self.angular=np.array([1.,2.,3.]);self.joint_velocity=np.array([1.])
    def set_world_pose(self,position):self.pos=np.asarray(position)
    def set_linear_velocity(self,value):self.linear=np.asarray(value)
    def set_angular_velocity(self,value):self.angular=np.asarray(value)
    def set_joint_velocities(self,value):self.joint_velocity=np.asarray(value)
    def get_linear_velocity(self):return self.linear
    def get_local_pose(self):return self.pos,np.array([1.,0.,0.,0.])
    def get_world_pose(self):return self.pos,np.array([1.,0.,0.,0.])
    def get_joint_positions(self):return np.array([0.])
    def get_joint_velocities(self):return np.array([0.])


class Gravity:
    def __init__(self):self.parked=set();self.log=[]
    def park(self,obj):
        assert obj not in self.parked;self.parked.add(obj);self.log.append(('park',obj.usd_prim_path))
    def activate(self,obj):
        assert obj in self.parked;self.parked.remove(obj);self.log.append(('activate',obj.usd_prim_path))
    def audit(self,obj,*,active):
        assert (obj not in self.parked)==active
        return [{'current':not active}]


def fixture(monkeypatch):
    monkeypatch.setitem(sys.modules,'robodojo_runtime.parked_articulation_gravity',
                        SimpleNamespace(ParkedArticulationGravity=Gravity))
    initial=layout(0);row=initial['Articulation']['toaster'][0]
    row.update(inst_name='toaster-0',prim_path='/World/toaster-0')
    active=Actor(row)
    class Manager:
        saved_layouts=[layout(0)]
        def _generate_object_paths(self,lane,cat,model,type):return f'/World/toaster-{model}',f'toaster-{model}'
        def get_saved_object_usd_path(self,*args):return '/asset.usdz'
        def load_saved_layout(self,lane,articulation_paths):
            result=deepcopy(self.saved_layouts[0]);path,name=articulation_paths['toaster'][0]
            result['Articulation']['toaster'][0].update(prim_path=path,inst_name=name)
            return result
        def get_instance_name(self,lane,label):return scene.config['env0']['Articulation']['toaster'][0]['inst_name']
        def get_scene_object(self,lane,name):return scene._articulation_objects[0][name]
    class Scene:
        num_envs=1;config={'env0':initial};_articulation_objects=[{'toaster-0':active}]
        pending_initialization=[active];layout_manager=Manager()
        sim=SimpleNamespace(sim=SimpleNamespace(current_time_step_index=1))
        def spawn_category_objects(self,lane,cat,rows):
            assert lane==0 and cat=='toaster'
            obj=Actor(rows[0]);self._articulation_objects[0][rows[0]['inst_name']]=obj
            self.pending_initialization.append(obj)
    scene=Scene();pool=NativeToasterPool('make_toast',[layout(0),layout(1)])
    seen=[];monkeypatch.setattr(pool,'_visibility',lambda scene,obj,visible:seen.append((obj.usd_prim_path,visible)))
    monkeypatch.setattr(pool,'_prepare_gravity',lambda scene,obj:[])
    return scene,pool,seen


def test_preplay_inventory_switches_models_without_new_actors(monkeypatch):
    scene,pool,seen=fixture(monkeypatch);pool.spawn_before_play(scene,0)
    assert pool.phase=='spawned' and set(scene._articulation_objects[0])=={'toaster-0','toaster-1'}
    pool.finish_initialization(scene)
    assert set(scene._articulation_objects[0])=={'toaster-0'} and len(scene.pending_initialization)==1
    scene.layout_manager.saved_layouts[0]=layout(1);pool.bind_layout(scene,0)
    assert pool.active==1 and set(scene._articulation_objects[0])=={'toaster-1'}
    assert pool.objects[0][2].pos[2] < -900 and pool.objects[1][2] not in pool.gravity.parked
    scene.layout_manager.saved_layouts[0]=layout(0);pool.bind_layout(scene,0)
    assert pool.active==0 and set(scene._articulation_objects[0])=={'toaster-0'}
    assert len(pool.objects)==2 and pool.objects[1][2].pos[2] < -900
    assert seen==[('/World/toaster-1',False),('/World/toaster-1',False),
                  ('/World/toaster-0',False),('/World/toaster-1',True),
                  ('/World/toaster-1',False),('/World/toaster-0',True)]


def test_changed_identity_or_pool_scope_fails_closed(monkeypatch):
    scene,pool,_=fixture(monkeypatch);pool.spawn_before_play(scene,0);pool.finish_initialization(scene)
    changed=layout(1);changed['Articulation']['toaster'][0]['physics']['mass']=.2
    scene.layout_manager.saved_layouts[0]=changed
    with pytest.raises(ValueError):pool.bind_layout(scene,0)
    assert pool.active==0 and set(scene._articulation_objects[0])=={'toaster-0'}
    with pytest.raises(ValueError):pool.spawn_before_play(scene,0)


def test_initial_and_subsequent_reset_explicitly_park_inactive_actor(monkeypatch):
    scene,pool,_=fixture(monkeypatch);pool.spawn_before_play(scene,0)
    inactive=pool.objects[1][2]
    # Physics initialization need not retain the authored pre-play translation.
    inactive.pos=np.array([0.,0.,1.])
    pool.finish_initialization(scene)
    assert inactive.pos[2] < -900
    assert np.all(inactive.linear==0) and np.all(inactive.angular==0)
    assert np.all(inactive.joint_velocity==0)
    # A later simulation reset can also restore an inactive actor's pose.
    inactive.pos=np.array([0.,0.,1.]);inactive.linear=np.array([1.,2.,3.])
    pool.repark_inactive(scene)
    assert inactive.pos[2] < -900 and np.all(inactive.linear==0)
    assert set(scene._articulation_objects[0])=={'toaster-0'}


def test_snapshot_rejects_an_inactive_actor_that_left_the_parked_area(monkeypatch):
    scene,pool,_=fixture(monkeypatch);pool.spawn_before_play(scene,0);pool.finish_initialization(scene)
    scene.stage=SimpleNamespace(GetPrimAtPath=lambda path:path)
    monkeypatch.setitem(sys.modules,'pxr',SimpleNamespace(UsdGeom=SimpleNamespace(
        Imageable=lambda path:SimpleNamespace(ComputeVisibility=lambda:'invisible' if path.endswith('-1') else 'inherited'))))
    sim=SimpleNamespace(current_time_step_index=123)
    env=SimpleNamespace(scene_manager=scene,sim=SimpleNamespace(sim=sim))
    snap=pool.snapshot(env)
    assert snap['physics_tick']==123 and snap['active']['model']==0 and snap['pool']['1']['active'] is False
    assert snap['pool']['1']['visibility']=='invisible'
    monkeypatch.setitem(sys.modules,'pxr',SimpleNamespace(UsdGeom=SimpleNamespace(
        Imageable=lambda path:SimpleNamespace(ComputeVisibility=lambda:'inherited'))))
    with pytest.raises(ValueError,match='visible'):pool.snapshot(env)
    monkeypatch.setitem(sys.modules,'pxr',SimpleNamespace(UsdGeom=SimpleNamespace(
        Imageable=lambda path:SimpleNamespace(ComputeVisibility=lambda:'invisible' if path.endswith('-1') else 'inherited'))))
    pool.objects[1][2].pos=np.array([0.,0.,1.])
    with pytest.raises(ValueError,match='not parked'):pool.snapshot(env)


def test_pool_requires_isolated_toaster_and_is_mutually_exclusive():
    cfg={'native_benchmark_episode_stream':True,'random':True,'layout_rng_seed':1,
         'task_name':'make_toast','native_benchmark_toaster_pool':True}
    assert bridge._native_benchmark_stream(cfg,1) is not None
    for changes,lanes in (({'task_name':'press_by_number'},1),({'native_benchmark_episode_stream':False},1),
                          ({'native_benchmark_toaster_pool':'yes'},1),({'native_benchmark_toaster_rebind':True},1),({},2)):
        with pytest.raises(ValueError,match='native_benchmark_toaster_pool'):
            bridge._native_benchmark_stream(cfg|changes,lanes)
