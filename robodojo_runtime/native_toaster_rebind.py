"""Experimental same-model native toaster binding for an isolated replay.

This does not create or park another actor. A model or configuration change
fails closed; consequently it is not a whole-task benchmark implementation.
"""
import math

from robodojo_runtime.native_articulation_rebind import _identity

MODELS={'make_toast':frozenset({0,1}),'make_toast_random':frozenset({2,4})}


def only(config,task):
    art=config.get('Articulation',{})
    if task not in MODELS or set(art)!={'toaster'} or len(art['toaster'])!=1:
        raise ValueError('Same-model toaster binding requires one supported toaster')
    row=art['toaster'][0]
    if (row.get('category')!='toaster' or type(row.get('category_idx')) is not int
            or row['category_idx'] not in MODELS[task] or row.get('label')!='toaster'
            or row.get('physics',{}).get('type')!='articulation'):
        raise ValueError('Native toaster identity differs')
    return row


def plan(previous_config,new_layout,collection,task):
    old,new=only(previous_config,task),only(new_layout,task)
    if _identity(old)!=_identity(new):raise ValueError('Native toaster model or configuration changed')
    name,path=old.get('inst_name'),old.get('prim_path')
    if not isinstance(name,str) or not isinstance(path,str) or set(collection)!={name}:
        raise ValueError('Native toaster registry differs')
    obj=collection[name]
    if getattr(obj,'usd_prim_path',None)!=path:raise ValueError('Native toaster path differs')
    for key,size in (('default_pos',3),('default_ori',4)):
        value=new.get(key)
        if not isinstance(value,(list,tuple)) or len(value)!=size or not all(
                isinstance(x,(int,float)) and not isinstance(x,bool) and math.isfinite(x) for x in value):
            raise ValueError('Invalid toaster '+key)
    if not any(new['default_ori']):raise ValueError('Invalid toaster quaternion')
    return {'toaster':[(path,name)]},obj


def apply(obj,expanded,task):
    row=only(expanded,task)
    if row.get('prim_path')!=obj.usd_prim_path:raise ValueError('Expanded toaster path differs')
    obj.instance_config=row;obj.default_pos=row['default_pos'];obj.default_ori=row['default_ori']


def snapshot(env):
    """Read the active toaster pose/joints without stepping the simulation."""
    import numpy as np
    manager=env.scene_manager.layout_manager;tick=int(env.sim.sim.current_time_step_index)
    name=manager.get_instance_name(0,'toaster');obj=manager.get_scene_object(0,name)
    if obj is None:raise ValueError('Active native toaster missing')
    def values(value,size=None):
        if hasattr(value,'detach'):value=value.detach().cpu().numpy()
        array=np.asarray(value,dtype=float).reshape(-1)
        if (size is not None and array.size!=size) or not np.isfinite(array).all():
            raise ValueError('Invalid native toaster readback')
        return array.tolist()
    pos,ori=obj.get_local_pose()
    row=dict(name=name,prim_path=obj.usd_prim_path,model=int(obj.instance_config['category_idx']),
             target_pos=values(obj.default_pos,3),target_ori=values(obj.default_ori,4),
             pos=values(pos,3),ori=values(ori,4),joint_initial=values(obj.initial_joint_positions),
             joint_pos=values(obj.get_joint_positions()),joint_velocity=values(obj.get_joint_velocities()))
    if int(env.sim.sim.current_time_step_index)!=tick:raise ValueError('Native toaster readback advanced physics')
    if not row['joint_pos'] or len(row['joint_initial'])!=len(row['joint_pos']) or len(row['joint_velocity'])!=len(row['joint_pos']):
        raise ValueError('Native toaster joint readback is incomplete')
    row['physics_tick']=tick
    return row
