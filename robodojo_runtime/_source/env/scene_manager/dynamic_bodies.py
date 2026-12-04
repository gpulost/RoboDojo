"""Restore independent PhysX actors embedded in a placed USD asset."""

import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics
import torch


def ensure_graph_nodes(root):
    """Load the installed Kit providers required by this composed asset before play."""
    node_types = {prim.GetAttribute("node:type").Get() for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies())
                  if prim.GetTypeName() == "OmniGraphNode"}
    if not node_types:
        return
    import omni.graph.core as og
    import omni.kit.app

    present = set(og.get_registered_nodes())
    missing = node_types - present
    if not missing:
        return
    manager = omni.kit.app.get_app().get_extension_manager()
    installed = {ext["name"] for ext in manager.get_extensions()}
    for node_type in sorted(missing):
        providers = [name for name in installed if node_type.startswith(name + ".")]
        if providers:
            manager.set_extension_enabled_immediate(max(providers, key=len), True)
        # Kit reports a type version even for an unavailable node implementation.
        if node_type not in og.get_registered_nodes():
            raise RuntimeError(f"OmniGraph implementation {node_type!r} unavailable for {root.GetPath()}")


class DynamicChildBody:
    def __init__(self, root, prim, cache):
        self.root = root
        self.path = str(prim.GetPath())
        self.relative = cache.GetLocalToWorldTransform(prim) * cache.GetLocalToWorldTransform(root).GetInverse()
        api = UsdPhysics.RigidBodyAPI(prim)
        self.kinematic = bool(api.GetKinematicEnabledAttr().Get())
        self.authored_velocity = np.concatenate((api.GetVelocityAttr().Get(),
                                                 np.deg2rad(api.GetAngularVelocityAttr().Get())))
        # PhysX can write the simulated child transforms back to the USD stage.
        # Preserve the source op order, values and precision used by the asset.
        self.usd_ops = []
        if prim != root and not prim.IsInstanceProxy():
            xform = UsdGeom.Xformable(prim)
            attrs = [op.GetAttr() for op in xform.GetOrderedXformOps()]
            attrs.append(xform.GetXformOpOrderAttr())
            self.usd_ops = [(attr, attr.Get()) for attr in attrs if attr.Get() is not None]
        # A runtime graph can update contact surface velocity independently of
        # the actor velocity. Capture its USD schema values before graph execution.
        self.surface_attrs = [(attr, attr.Get()) for attr in prim.GetAttributes()
                              if attr.GetNamespace() == "physxSurfaceVelocity" and attr.Get() is not None]
        self.view = None

    @classmethod
    def capture(cls, root):
        cache = UsdGeom.XformCache()
        return [cls(root, prim, cache) for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies())
                if prim.HasAPI(UsdPhysics.RigidBodyAPI) and
                UsdPhysics.RigidBodyAPI(prim).GetRigidBodyEnabledAttr().Get()]

    def initialize(self, simulation):
        self.view = simulation.create_rigid_body_view(self.path)
        if self.view.count != 1:
            raise RuntimeError(f"Expected one PhysX rigid body at {self.path}, found {self.view.count}")
        self.indices = torch.tensor([0], dtype=torch.int32, device=self.view.get_transforms().device)

    def enable_for_placement(self):
        # Kit can forward a USD edit to PhysX immediately, including velocity edits.
        disabled = self.view.get_disable_simulations().reshape(-1)
        if bool(disabled[0]):
            self.view.set_disable_simulations(torch.zeros_like(disabled), self.indices.to(disabled.device))

    def restore_usd(self):
        for attr, value in (*self.usd_ops, *self.surface_attrs):
            if attr.Get() != value:
                attr.Set(value)

    def reset(self, active, root_world):
        world = self.relative * root_world
        rotation = world.RemoveScaleShear().ExtractRotationQuat().GetNormalized()
        self.expected_pose = np.array([*world.ExtractTranslation(), *rotation.GetImaginary(), rotation.GetReal()], dtype=np.float32)
        self.expected_velocity = self.authored_velocity if active else np.zeros(6)
        self.expected_disabled = not active

        disabled = self.view.get_disable_simulations().reshape(-1)
        flag_indices = self.indices.to(device=disabled.device)
        if self.kinematic and not bool(disabled[0]):
            # PhysX clears stale kinematic velocity and pending targets when disabled.
            self.view.set_disable_simulations(torch.ones_like(disabled), flag_indices)
        if self.kinematic or bool(disabled[0]):
            self.view.set_disable_simulations(torch.zeros_like(disabled), flag_indices)
        pose = self.view.get_transforms().new_tensor(self.expected_pose[None, :])
        self.view.set_transforms(pose, self.indices)
        if self.kinematic:
            self.view.set_kinematic_targets(pose, self.indices)
        else:
            velocities = self.view.get_velocities().new_tensor(self.expected_velocity[None, :])
            self.view.set_velocities(velocities, self.indices)
        if not active:
            self.view.set_disable_simulations(torch.ones_like(disabled), flag_indices)

    def read(self):
        return dict(path=self.path, kinematic=self.kinematic,
                    pose_xyzw=self.view.get_transforms()[0].tolist(),
                    velocity=self.view.get_velocities()[0].tolist(),
                    surface={attr.GetName(): np.asarray(attr.Get()).tolist() for attr, _ in self.surface_attrs},
                    simulation_disabled=bool(self.view.get_disable_simulations().reshape(-1)[0]))

    def verify(self, lane):
        actual = self.read()
        for attr, value in self.surface_attrs:
            if attr.Get() != value:
                raise RuntimeError(f"Dynamic rigid body {self.path} {attr.GetName()} diverged in lane {lane}: "
                                   f"actual={attr.Get()}, expected={value}")
        pose = np.array(actual["pose_xyzw"])
        if np.dot(pose[3:], self.expected_pose[3:]) < 0:
            pose[3:] *= -1
        for field, value, target in (("pose_xyzw", pose, self.expected_pose),
                                     ("velocity", actual["velocity"], self.expected_velocity),
                                     ("simulation_disabled", actual["simulation_disabled"], self.expected_disabled)):
            if not np.allclose(value, target, atol=1e-5, rtol=0):
                raise RuntimeError(f"Dynamic rigid body {self.path} {field} diverged in lane {lane}: "
                                   f"actual={value}, expected={target}")
