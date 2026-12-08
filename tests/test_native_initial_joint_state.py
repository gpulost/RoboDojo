import ast
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from robodojo_runtime.native_initial_joint_state import initialize_preserving_initial_joints


@pytest.mark.parametrize('make', [lambda v:np.array(v,dtype=np.float32),lambda v:torch.tensor(v,dtype=torch.float32)])
def test_reinitialization_keeps_first_joint_state_after_real_change(make):
    class Actor:
        current=make([-1.919862])
        def initialize(self):self.initial_joint_positions=self.current
    actor=Actor();initialize_preserving_initial_joints(actor)
    actor.current=make([-1.00713]);initialize_preserving_initial_joints(actor)
    assert float(actor.initial_joint_positions[0])==pytest.approx(-1.919862,abs=1e-6)
    actor.current[0]=0
    assert float(actor.initial_joint_positions[0])==pytest.approx(-1.919862,abs=1e-6)
    if isinstance(actor.initial_joint_positions,torch.Tensor):
        assert actor.initial_joint_positions.device==actor.current.device


def test_failed_reinitialization_preserves_previous_state():
    class Actor:
        initial_joint_positions=np.array([.2])
        def initialize(self):self.initial_joint_positions=np.array([.9]);raise RuntimeError('view failed')
    actor=Actor()
    with pytest.raises(RuntimeError,match='view failed'):initialize_preserving_initial_joints(actor)
    assert actor.initial_joint_positions.tolist()==[.2]


@pytest.mark.parametrize('make', [lambda v:np.array(v,dtype=np.float32),lambda v:torch.tensor(v,dtype=torch.float32)])
def test_first_capture_does_not_alias_mutable_getter_buffer(make):
    class Actor:
        def __init__(self):self.current=make([.2])
        def initialize(self):self.initial_joint_positions=self.current
    actor=Actor();initialize_preserving_initial_joints(actor)
    actor.current[0]=.9
    assert float(actor.initial_joint_positions[0])==pytest.approx(.2,abs=1e-6)
    initialize_preserving_initial_joints(actor)
    assert float(actor.initial_joint_positions[0])==pytest.approx(.2,abs=1e-6)


@pytest.mark.parametrize('flag', [None,'_native_benchmark_articulation_rebind',
    '_native_benchmark_button_rebind','_native_benchmark_swap_button_rebind',
    '_native_benchmark_laptop_rebind','_native_benchmark_toaster_rebind',
    '_native_benchmark_toaster_pool','_native_benchmark_laptop_pool'])
def test_scene_reinitialization_preserves_joints_only_for_reused_actors(flag):
    path=Path(__file__).resolve().parents[1]/'robodojo_runtime/_source/env/scene_manager/scene_manager.py'
    tree=ast.parse(path.read_text());original=next(x for x in tree.body if isinstance(x,ast.ClassDef) and x.name=='SceneManager')
    method=next(x for x in original.body if isinstance(x,ast.FunctionDef) and x.name=='post_init')
    module=ast.Module(body=[ast.ClassDef(name='Scene',bases=[],keywords=[],body=[method],decorator_list=[])],type_ignores=[])
    scope={};exec(compile(ast.fix_missing_locations(module),str(path),'exec'),scope)
    class Actor:
        initial_joint_positions=np.array([.2])
        def initialize(self):self.initial_joint_positions=np.array([.9])
    actor=Actor();scene=scope['Scene']();scene.num_envs=1
    scene._rigid_and_dynamic_objects=[{}];scene._articulation_objects=[{'active':actor}]
    if flag:
        value=SimpleNamespace(phase='ready',repark_inactive=lambda _:None) if flag.endswith('_pool') else True
        setattr(scene,flag,value)
    scene.post_init()
    assert actor.initial_joint_positions.tolist()==([.2] if flag else [.9])
