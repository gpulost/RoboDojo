"""Read the selected laptop actor without advancing physics."""

def snapshot(env):
    """Read the active laptop pose/joints without stepping the simulation."""
    import numpy as np
    manager=env.scene_manager.layout_manager;tick=int(env.sim.sim.current_time_step_index)
    name=manager.get_instance_name(0,'laptop');obj=manager.get_scene_object(0,name)
    if obj is None:raise ValueError('Active native laptop missing')
    def values(value,size=None):
        if hasattr(value,'detach'):value=value.detach().cpu().numpy()
        array=np.asarray(value,dtype=float).reshape(-1)
        if (size is not None and array.size!=size) or not np.isfinite(array).all():
            raise ValueError('Invalid native laptop readback')
        return array.tolist()
    pos,ori=obj.get_local_pose()
    row=dict(name=name,prim_path=obj.usd_prim_path,model=int(obj.instance_config['category_idx']),
             target_pos=values(obj.default_pos,3),target_ori=values(obj.default_ori,4),
             pos=values(pos,3),ori=values(ori,4),joint_initial=values(obj.initial_joint_positions),
             joint_pos=values(obj.get_joint_positions()),joint_velocity=values(obj.get_joint_velocities()))
    if int(env.sim.sim.current_time_step_index)!=tick:raise ValueError('Native laptop readback advanced physics')
    if not row['joint_pos'] or len(row['joint_initial'])!=len(row['joint_pos']) or len(row['joint_velocity'])!=len(row['joint_pos']):
        raise ValueError('Native laptop joint readback is incomplete')
    row['physics_tick']=tick
    return row
