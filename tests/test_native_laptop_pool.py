from copy import deepcopy
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from robodojo_runtime import bridge
from robodojo_runtime.native_laptop_catalog import LaptopCatalog
from robodojo_runtime.native_laptop_pool import NativeLaptopPool

TASK='store_laptop_and_headphones_random'


def layout(model):
    return {'Articulation':{'laptop':[{'category':'laptop','category_idx':model,'label':'laptop',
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
    def __init__(self):self.parked=set()
    def park(self,obj):assert obj not in self.parked;self.parked.add(obj)
    def activate(self,obj):assert obj in self.parked;self.parked.remove(obj)
    def audit(self,obj,*,active):
        assert (obj not in self.parked)==active
        return [{'current':not active,'original':False}]


def fixture(monkeypatch):
    monkeypatch.setitem(sys.modules,'robodojo_runtime.parked_articulation_gravity',
                        SimpleNamespace(ParkedArticulationGravity=Gravity))
    initial=layout(1);row=initial['Articulation']['laptop'][0]
    row.update(inst_name='laptop-1',prim_path='/World/laptop-1');active=Actor(row)
    class Manager:
        saved_layouts=[layout(1)]
        def _generate_object_paths(self,lane,cat,model,type):return f'/World/laptop-{model}',f'laptop-{model}'
        def get_saved_object_usd_path(self,*args):return '/asset.usdz'
        def load_saved_layout(self,lane,articulation_paths):
            result=deepcopy(self.saved_layouts[0]);path,name=articulation_paths['laptop'][0]
            result['Articulation']['laptop'][0].update(prim_path=path,inst_name=name)
            return result
        def get_instance_name(self,lane,label):return scene.config['env0']['Articulation']['laptop'][0]['inst_name']
        def get_scene_object(self,lane,name):return scene._articulation_objects[0][name]
    class Scene:
        num_envs=1;config={'env0':initial};_articulation_objects=[{'laptop-1':active}]
        pending_initialization=[active];layout_manager=Manager()
        sim=SimpleNamespace(sim=SimpleNamespace(current_time_step_index=1))
        def spawn_category_objects(self,lane,cat,rows):
            assert lane==0 and cat=='laptop'
            obj=Actor(rows[0]);self._articulation_objects[0][rows[0]['inst_name']]=obj
            self.pending_initialization.append(obj)
    scene=Scene();pool=NativeLaptopPool(TASK,[layout(1),layout(2),layout(3)])
    seen=[];monkeypatch.setattr(pool,'_visibility',lambda scene,obj,visible:seen.append((obj.usd_prim_path,visible)))
    monkeypatch.setattr(pool,'_prepare_gravity',lambda scene,obj:[])
    return scene,pool,seen


def test_three_models_are_created_before_play_then_switched_and_parked(monkeypatch):
    scene,pool,seen=fixture(monkeypatch);pool.spawn_before_play(scene,0)
    assert set(scene._articulation_objects[0])=={'laptop-1','laptop-2','laptop-3'}
    pool.finish_initialization(scene)
    assert set(scene._articulation_objects[0])=={'laptop-1'} and len(scene.pending_initialization)==1
    for model in (3,2,1):
        scene.layout_manager.saved_layouts[0]=layout(model);pool.bind_layout(scene,0)
        assert pool.active==model and set(scene._articulation_objects[0])=={f'laptop-{model}'}
        assert all((obj in pool.gravity.parked)==(mid!=model) for mid,(_,_,obj) in pool.objects.items())
        assert all(obj.pos[2]<-900 for mid,(_,_,obj) in pool.objects.items() if mid!=model)
    assert len(pool.objects)==3 and seen


def test_snapshot_requires_inactive_visibility_and_position(monkeypatch):
    scene,pool,_=fixture(monkeypatch);pool.spawn_before_play(scene,0);pool.finish_initialization(scene)
    scene.stage=SimpleNamespace(GetPrimAtPath=lambda path:path)
    monkeypatch.setitem(sys.modules,'pxr',SimpleNamespace(UsdGeom=SimpleNamespace(
        Imageable=lambda path:SimpleNamespace(ComputeVisibility=lambda:'inherited' if path.endswith('-1') else 'invisible'))))
    sim=SimpleNamespace(current_time_step_index=123);env=SimpleNamespace(scene_manager=scene,sim=SimpleNamespace(sim=sim))
    snap=pool.snapshot(env);assert snap['active']['model']==1 and set(snap['pool'])=={'1','2','3'}
    monkeypatch.setitem(sys.modules,'pxr',SimpleNamespace(UsdGeom=SimpleNamespace(
        Imageable=lambda path:SimpleNamespace(ComputeVisibility=lambda:'inherited'))))
    with pytest.raises(ValueError,match='visible'):pool.snapshot(env)
    monkeypatch.setitem(sys.modules,'pxr',SimpleNamespace(UsdGeom=SimpleNamespace(
        Imageable=lambda path:SimpleNamespace(ComputeVisibility=lambda:'inherited' if path.endswith('-1') else 'invisible'))))
    pool.objects[2][2].pos=np.array([0.,0.,1.])
    with pytest.raises(ValueError,match='not parked'):pool.snapshot(env)


def test_initial_and_subsequent_reset_explicitly_park_inactive_actors(monkeypatch):
    scene,pool,_=fixture(monkeypatch);pool.spawn_before_play(scene,0)
    for model in (2,3):pool.objects[model][2].pos=np.array([0.,0.,1.])
    pool.finish_initialization(scene)
    for model in (2,3):
        actor=pool.objects[model][2]
        assert actor.pos[2]<-900 and np.all(actor.linear==0) and np.all(actor.angular==0)
        assert np.all(actor.joint_velocity==0)
        actor.pos=np.array([0.,0.,1.]);actor.linear=np.array([1.,2.,3.])
    pool.repark_inactive(scene)
    for model in (2,3):
        actor=pool.objects[model][2]
        assert actor.pos[2]<-900 and np.all(actor.linear==0)
    assert set(scene._articulation_objects[0])=={'laptop-1'}


def test_catalog_rejects_changed_identity_and_incomplete_inventory():
    cat=LaptopCatalog(TASK,[layout(1),layout(2),layout(3)])
    assert cat.select(layout(1))==1 and cat.inactive_models(layout(3))=={1,2}
    bad=layout(3);bad['Articulation']['laptop'][0]['physics']['mass']=.2
    with pytest.raises(ValueError):cat.select(bad)
    with pytest.raises(ValueError):LaptopCatalog(TASK,[layout(1),layout(3)])
    with pytest.raises(ValueError):LaptopCatalog('store_laptop_and_headphones',[layout(1),layout(2),layout(3)])


def test_pool_flag_requires_isolated_random_task():
    cfg={'native_benchmark_episode_stream':True,'random':True,'layout_rng_seed':1,
         'task_name':TASK,'native_benchmark_laptop_pool':True}
    assert bridge._native_benchmark_stream(cfg,1) is not None
    for change,lanes in (({'task_name':'store_laptop_and_headphones'},1),
                         ({'native_benchmark_laptop_pool':'yes'},1),
                         ({'native_benchmark_episode_stream':False},1),({},2)):
        with pytest.raises(ValueError,match='native_benchmark_laptop_pool'):
            bridge._native_benchmark_stream(cfg|change,lanes)
