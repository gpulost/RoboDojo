"""Experimental two-model pre-play pool for isolated native toaster replay.

The inactive actor is additional scene topology; it is parked far below the
scene, hidden and has gravity suspended. This is a separately identified
condition and requires GPU isolation and joint/readback validation.
"""
from copy import deepcopy

import numpy as np
import torch

from robodojo_runtime.native_articulation_rebind import _identity
from robodojo_runtime.parked_articulation_readback import parked_readback
from robodojo_runtime.native_toaster_catalog import ToasterCatalog, record


class NativeToasterPool:
    def __init__(self,task,layouts):
        self.catalog=ToasterCatalog(task,layouts)
        self.task=task
        self.objects={}
        self.active=None
        self.gravity=None
        self.ever_parked=set()
        self.gravity_schema_additions={}
        self.parked_at_tick={}
        self.phase='new'

    @staticmethod
    def _visibility(scene,obj,visible):
        from pxr import UsdGeom
        prim=scene.stage.GetPrimAtPath(obj.usd_prim_path)
        if not prim or not prim.IsValid():raise ValueError('Missing native toaster prim')
        image=UsdGeom.Imageable(prim)
        if not image:raise ValueError('Native toaster is not imageable')
        if visible:image.MakeVisible()
        else:image.MakeInvisible()

    @staticmethod
    def _prepare_gravity(scene,obj):
        """Expose the authored/default gravity state before PhysX first plays."""
        from pxr import PhysxSchema, Usd, UsdPhysics
        root=scene.stage.GetPrimAtPath(obj.usd_prim_path)
        if not root or not root.IsValid():raise ValueError('Missing native toaster root')
        added=[];links=0
        for prim in Usd.PrimRange(root):
            if not prim.HasAPI(UsdPhysics.RigidBodyAPI):continue
            links+=1;attr=prim.GetAttribute('physxRigidBody:disableGravity')
            if attr and type(attr.Get()) is bool and not attr.GetNumTimeSamples():continue
            if prim.IsInstanceProxy() or prim.HasAPI(PhysxSchema.PhysxRigidBodyAPI):
                raise ValueError('Invalid toaster link gravity state')
            api=PhysxSchema.PhysxRigidBodyAPI.Apply(prim)
            attr=api.GetDisableGravityAttr()
            if not api or not attr or attr.Get() is not False or attr.GetNumTimeSamples():
                raise ValueError('Unable to establish default toaster gravity')
            added.append(str(prim.GetPath()))
        if not links:raise ValueError('Toaster has no rigid links')
        return added

    def spawn_before_play(self,scene,lane):
        if self.phase!='new' or scene.num_envs!=1 or lane!=0:
            raise ValueError('Unexpected native toaster pool startup')
        previous=scene.config['env0'];active=record(previous);model=self.catalog.select(previous)
        collection=scene._articulation_objects[0];name,path=active.get('inst_name'),active.get('prim_path')
        if set(collection)!={name} or not isinstance(path,str) or collection[name].usd_prim_path!=path:
            raise ValueError('Unexpected native toaster startup registry')
        self.objects[model]=(path,name,collection[name]);self.active=model
        for other in sorted(set(self.catalog.models)-{model}):
            row=deepcopy(self.catalog.models[other]);row['default_pos']=[0.,0.,-1000.-10.*other]
            path,name=scene.layout_manager._generate_object_paths(0,'toaster',other,type='articulation')
            row.update(prim_path=path,inst_name=name,
                       usd_path=scene.layout_manager.get_saved_object_usd_path('Articulation','toaster',row))
            scene.spawn_category_objects(0,'toaster',[row])
            obj=collection.get(name)
            if obj is None or obj.usd_prim_path!=path:raise ValueError('Inactive toaster was not created')
            self._visibility(scene,obj,False)
            self.objects[other]=(path,name,obj)
        if set(self.objects)!=set(self.catalog.models) or len(set(collection))!=len(self.objects):
            raise ValueError('Native toaster pool inventory differs')
        for model,(_,_,obj) in self.objects.items():
            self.gravity_schema_additions[str(model)]=self._prepare_gravity(scene,obj)
        self.phase='spawned'

    def finish_initialization(self,scene):
        if self.phase!='spawned':raise ValueError('Unexpected native toaster pool initialization')
        from robodojo_runtime.parked_articulation_gravity import ParkedArticulationGravity
        self.gravity=ParkedArticulationGravity()
        collection=scene._articulation_objects[0]
        for model,(_,name,obj) in self.objects.items():
            if model==self.active:continue
            self.gravity.park(obj);self.ever_parked.add(model)
            self._place_parked(scene,model,obj)
            self._visibility(scene,obj,False)
            if collection.pop(name,None) is not obj:raise ValueError('Inactive toaster registry changed')
            scene.pending_initialization[:]=[x for x in scene.pending_initialization if x is not obj]
        self.phase='ready'

    def _place_parked(self,scene,model,obj):
        """Keep an inactive live articulation outside the working scene."""
        far=np.array([0.,0.,-1000.-10.*model],dtype=np.float32)
        obj.set_world_pose(position=far+obj.env_origin.detach().cpu().numpy())
        obj.set_linear_velocity(torch.zeros(3,dtype=torch.float32))
        obj.set_angular_velocity(torch.zeros(3,dtype=torch.float32))
        obj.set_joint_velocities(torch.zeros_like(torch.as_tensor(obj.initial_joint_positions)))
        self.parked_at_tick[model]=int(scene.sim.sim.current_time_step_index)

    def repark_inactive(self,scene):
        """Reassert parking after the native simulation reset, without stepping."""
        if self.phase!='ready':raise ValueError('Native toaster pool is not ready')
        for model,(_,_,obj) in self.objects.items():
            if model==self.active:continue
            self.gravity.audit(obj,active=False)
            self._place_parked(scene,model,obj)
            self._visibility(scene,obj,False)

    def bind_layout(self,scene,lane):
        if self.phase!='ready' or lane!=0:raise ValueError('Native toaster pool is not ready')
        manager=scene.layout_manager;previous=scene.config['env0'];new=manager.saved_layouts[0]
        old=self.catalog.select(previous);target=self.catalog.select(new)
        if old!=self.active or set(scene._articulation_objects[0])!={self.objects[old][1]}:
            raise ValueError('Native toaster active registry differs')
        if _identity(record(previous))!=self.catalog.identities[old]:
            raise ValueError('Native toaster previous identity differs')
        path,name,obj=self.objects[target]
        if obj.usd_prim_path!=path:raise ValueError('Native toaster pool path differs')
        config=manager.load_saved_layout(0,articulation_paths={'toaster':[(path,name)]})
        row=record(config)
        if row['prim_path']!=path or _identity(row)!=self.catalog.identities[target]:
            raise ValueError('Expanded native toaster identity differs')
        if target!=old:
            old_obj=self.objects[old][2]
            self.gravity.park(old_obj);self.ever_parked.add(old)
            self._place_parked(scene,old,old_obj)
            self._visibility(scene,old_obj,False)
            self.gravity.activate(obj)
            self._visibility(scene,obj,obj.visual_cfg.get('visible',True))
            scene._articulation_objects[0].clear();scene._articulation_objects[0][name]=obj
            self.active=target
        obj.instance_config=row;obj.default_pos=row['default_pos'];obj.default_ori=row['default_ori']
        scene.config['env0']=config

    def snapshot(self,env):
        """Read active and parked actors; this never steps or renders."""
        from pxr import UsdGeom
        from robodojo_runtime.native_toaster_rebind import snapshot
        if self.phase!='ready':raise ValueError('Native toaster pool is not ready')
        active=snapshot(env);tick=active['physics_tick'];rows={}
        for model,(path,name,obj) in self.objects.items():
            pos,ori=obj.get_local_pose()
            if hasattr(pos,'detach'):pos=pos.detach().cpu().numpy()
            if hasattr(ori,'detach'):ori=ori.detach().cpu().numpy()
            pos=np.asarray(pos,dtype=float).reshape(-1);ori=np.asarray(ori,dtype=float).reshape(-1)
            if pos.shape!=(3,) or ori.shape!=(4,) or not np.isfinite(pos).all() or not np.isfinite(ori).all():
                raise ValueError('Invalid pooled toaster pose')
            if model!=self.active:
                world_pos,_=obj.get_world_pose()
                parked=parked_readback(obj,model,world_pos,tick,self.parked_at_tick[model])
            else:parked=None
            prim=env.scene_manager.stage.GetPrimAtPath(path)
            image=UsdGeom.Imageable(prim)
            if not image:raise ValueError('Missing pooled toaster imageable')
            visibility=str(image.ComputeVisibility())
            if model!=self.active and visibility!='invisible':raise ValueError('Inactive toaster is visible')
            gravity=self.gravity.audit(obj,active=(model==self.active)) if model in self.ever_parked else None
            rows[str(model)]=dict(name=name,prim_path=path,active=(model==self.active),
                                  pos=pos.tolist(),ori=ori.tolist(),gravity=gravity,visibility=visibility,
                                  parked_readback=parked)
        if int(env.sim.sim.current_time_step_index)!=tick:raise ValueError('Toaster pool readback advanced physics')
        return dict(physics_tick=tick,active=active,pool=rows,
                    gravity_schema_additions=deepcopy(self.gravity_schema_additions))
