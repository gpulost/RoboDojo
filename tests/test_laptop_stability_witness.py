import ast
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch


def make_manager(env, get_pose):
    path=Path(__file__).resolve().parents[1]/'robodojo_runtime/_source/env/scene_manager/layout_manager.py'
    tree=ast.parse(path.read_text())
    original=next(x for x in tree.body if isinstance(x,ast.ClassDef) and x.name=='LayoutManager')
    method=next(x for x in original.body if isinstance(x,ast.FunctionDef) and x.name=='check_layout_stability')
    module=ast.Module(body=[ast.ClassDef(name='Manager',bases=[],keywords=[],body=[method],decorator_list=[])],type_ignores=[])
    scope={'os':os,'json':json,'np':np,'torch':torch,'cal_quat_dis':lambda a,b:0.}
    exec(compile(ast.fix_missing_locations(module),str(path),'exec'),scope)
    manager=scope['Manager']();manager.num_envs=1;manager.table_info=[{'height':.765}]
    row={'inst_name':'laptop_3','relative_plane':'table'}
    manager.object_records_by_type={'Rigid':SimpleNamespace(layout_records_by_env=[[]]),
                                    'Articulation':SimpleNamespace(layout_records_by_env=[[row]])}
    manager.get_instance_pose=lambda **kw:get_pose()
    return manager


def test_witness_records_first_actor_and_step_without_changing_threshold(tmp_path,monkeypatch):
    witness=tmp_path/'witness.jsonl';monkeypatch.setenv('ROBODOJO_STABILITY_WITNESS_PATH',str(witness))
    env=SimpleNamespace(success=[True],end_flag=[False],env_seeds=[537847898],_episode_layout_ids={0:25},ticks=0)
    def sim_step(**kw):env.ticks+=1
    env.sim_step=sim_step
    manager=make_manager(env,lambda: (np.array([0. if env.ticks==1 else .05,0.,.8]),np.array([1.,0.,0.,0.])))
    ok,unstable=manager.check_layout_stability(env)
    event=json.loads(witness.read_text().splitlines()[0])
    assert not ok and unstable==[0] and event['actor']=='laptop_3' and event['step']==1
    assert event['layout_file_id']==25 and event['sim_seed']==537847898 and event['position_limit_m']==.04


def test_witness_retains_missing_actor_exception(tmp_path,monkeypatch):
    witness=tmp_path/'witness.jsonl';monkeypatch.setenv('ROBODOJO_STABILITY_WITNESS_PATH',str(witness))
    env=SimpleNamespace(success=[True],end_flag=[False],env_seeds=[537847898],_episode_layout_ids={0:25},
                        sim_step=lambda **kw:None)
    def missing():raise AttributeError('missing actor')
    with pytest.raises(AttributeError,match='missing actor'):make_manager(env,missing).check_layout_stability(env)
    event=json.loads(witness.read_text().splitlines()[0])
    assert event['event']=='pose_error' and event['actor']=='laptop_3' and event['step']==0
