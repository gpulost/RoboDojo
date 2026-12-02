import random

from isaacsim.core.api.materials.physics_material import PhysicsMaterial
from isaacsim.core.prims import SingleGeometryPrim, SingleRigidPrim
from isaacsim.core.simulation_manager import SimulationManager
from isaacsim.core.utils.prims import get_prim_at_path, is_prim_path_valid
from isaacsim.core.utils.stage import add_reference_to_stage
from isaacsim.core.utils.string import find_unique_string_name
import numpy as np
from omegaconf import DictConfig
import omni.usd
from pxr import Gf, Sdf, Usd, UsdGeom
import torch

from env.scene_manager.layout_manager import LayoutManager


class RigidObject(SingleRigidPrim, SingleGeometryPrim):
    """Rigid body object with physical properties and collision detection.
    Combines geometry (visual/collision) and rigid body dynamics.
    """

    def __init__(
        self,
        prim_path: str,
        usd_path: str,
        inst_config: DictConfig,
        env_origin: torch.Tensor,
        default_pos: tuple,
        default_ori: tuple,
        scale: tuple,
        pooled_geometry: str = "reference",
    ):
        if usd_path:
            prim = add_reference_to_stage(usd_path=usd_path, prim_path=prim_path)
        else:
            prim = get_prim_at_path(prim_path)
        if not prim or not prim.IsValid():
            error_message = (
                f"Failed to load USD from {usd_path} to {prim_path}"
                if usd_path
                else f"Failed to find an existing prim at path {prim_path}"
            )
            raise RuntimeError(error_message)

        """Initialize a rigid body object with geometry and physics properties."""
        self.stage = prim.GetStage()
        self._prim_path = prim_path
        prim_path_parts = prim_path.split("/")
        self.category_name = prim_path_parts[-2]
        self.instance_name = prim_path_parts[-1]
        self.model_name, self.model_id = LayoutManager.decode_inst_name(self.instance_name)

        self.instance_config = inst_config
        self.visual_config = self.instance_config.get("visual", {})
        self.physics_config = self.instance_config.get("physics", {})

        self.env_origin = env_origin
        if isinstance(self.env_origin, torch.Tensor):
            self.env_origin = self.env_origin.cpu().numpy().tolist()
        self.usd_path = usd_path
        self.usd_prim_path = prim_path
        self.default_pos = default_pos
        self.default_ori = default_ori
        self.scale = scale
        self.mass = min(self.physics_config.get("mass", 0.5), 0.5)
        self.visible = self.visual_config.get("visible", True)

        self._pooled_geometry = pooled_geometry
        material_path = prim_path + "/physics_material"
        if pooled_geometry == "native_instance":
            if not usd_path or not prim.SetInstanceable(True) or not prim.IsInstance():
                raise RuntimeError(f"Failed to instance pooled rigid asset at {prim_path}")
            # Instance descendants are shared. Keep this body's individually
            # authored material outside the instance and bind it at the body root.
            material_path = "/World/SharedPoolMaterials" + material_path
        elif pooled_geometry == "inactive_visual":
            self._pooled_visual = prim.GetChild("visual")
            collision = prim.GetChild("collision")
            if not self._pooled_visual.IsValid() or not collision.IsValid():
                raise ValueError(f"Missing independent visual and collision branches on {prim_path}")
            for child in Usd.PrimRange(self._pooled_visual, Usd.TraverseInstanceProxies()):
                schemas = child.GetAppliedSchemas()
                attributes = (attr.GetName() for attr in child.GetAuthoredAttributes())
                if any("phys" in schema.lower() for schema in schemas) or any(
                    name.lower().startswith(("physics:", "physx")) for name in attributes
                ):
                    raise ValueError(f"Visual branch contains physics on {child.GetPath()}")
            self._set_pooled_visual_active(False)

        self.physics_material_path = find_unique_string_name(
            material_path,
            lambda x: not is_prim_path_valid(x),
        )
        self.physics_material = PhysicsMaterial(
            prim_path=self.physics_material_path,
            static_friction=self.physics_config.get("static_friction", 0.6),
            dynamic_friction=self.physics_config.get("dynamic_friction", 1.5),
            restitution=self.physics_config.get("restitution", 0.0),
        )

        SingleGeometryPrim.__init__(
            self,
            prim_path=prim_path,
            name=self.instance_name,
            scale=self.scale,
            visible=self.visible,
            collision=False,
            track_contact_forces=False,
        )

        SingleRigidPrim.__init__(
            self,
            prim_path=prim_path,
            name=self.instance_name,
            translation=self.default_pos,
            orientation=self.default_ori,
            scale=self.scale,
        )
        self._default_linear_velocity = [0.0, 0.0, 0.0]
        self._default_angular_velocity = [0.0, 0.0, 0.0]

        self._setup_physics()

    def _get_object_transform(self, device=None):
        """
        Get Pose and Orientation Matrix

        Returns:
            Tuple of (obj_pos, obj_quat, device)
        """
        obj_translation, obj_orientation = self.get_local_pose()

        if device is None:
            if isinstance(obj_translation, torch.Tensor):
                device = obj_translation.device
            elif isinstance(obj_orientation, torch.Tensor):
                device = obj_orientation.device
            else:
                device = "cpu"

        if isinstance(obj_translation, torch.Tensor):
            obj_pos = obj_translation.to(dtype=torch.float32, device=device).squeeze()[:3]
        else:
            obj_pos = torch.tensor(obj_translation, dtype=torch.float32, device=device)[:3]

        if isinstance(obj_orientation, torch.Tensor):
            obj_quat = obj_orientation.to(dtype=torch.float32, device=device).squeeze()[:4]
        else:
            obj_quat = torch.tensor(obj_orientation, dtype=torch.float32, device=device)[:4]

        return obj_pos, obj_quat, device

    def _find_first_mesh_in_hierarchy(self, prim_path: str) -> str:
        start_prim = get_prim_at_path(prim_path)
        if not start_prim:
            return None
        iterator = (Usd.PrimRange(start_prim, Usd.TraverseInstanceProxies())
                    if start_prim.IsInstance() else Usd.PrimRange(start_prim))
        for prim in iterator:
            if prim.IsA(UsdGeom.Mesh):
                return prim.GetPath().pathString
        return None

    def sample_mesh_vertices(self):
        """
        Get current mesh vertex positions for this rigid object.

        Returns (points_world, points_local, pos_world, ori_world).
        """
        mesh_path = self._find_first_mesh_in_hierarchy(self._prim_path)
        if mesh_path is None:
            return np.array([]), np.array([]), None, None

        mesh_prim = UsdGeom.Mesh.Get(self.stage, mesh_path)
        points_local = np.array(mesh_prim.GetPointsAttr().Get(), dtype=np.float32)
        world_tf = omni.usd.get_world_transform_matrix(mesh_prim.GetPrim())

        points_world = np.array(
            [list(world_tf.Transform(Gf.Vec3d(float(p[0]), float(p[1]), float(p[2])))) for p in points_local],
            dtype=np.float32,
        )

        rot_quat = world_tf.ExtractRotationQuat()
        pos_world = np.array(world_tf.ExtractTranslation(), dtype=np.float32)
        ori_world = np.array([rot_quat.GetReal(), *rot_quat.GetImaginary()], dtype=np.float32)

        return points_world, points_local, pos_world, ori_world

    def get_bbox(self, is_relative=True):
        points_world, points_local, pos_world, ori_world = self.sample_mesh_vertices()

        if is_relative:
            pos = np.subtract(pos_world, self.env_origin)
        else:
            pos = pos_world
        ori = ori_world
        bbox = np.concatenate([points_local.min(axis=0), points_local.max(axis=0)])
        return pos, ori, bbox

    def hide_prim(self, prim_path: str):
        """
        Hide a prim by setting its visibility to invisible.
        This will make the prim and all its children invisible and ignored by physics.

        Args:
            prim_path: The prim path to hide
        """
        try:
            path = Sdf.Path(prim_path)
            prim = self.stage.GetPrimAtPath(path)
            if not prim.IsValid():
                print(f"Warning: Invalid prim path {prim_path}")
                return

            # Set visibility to invisible
            visibility_attribute = prim.GetAttribute("visibility")
            if visibility_attribute is None:
                # Create the visibility attribute if it doesn't exist
                imageable = UsdGeom.Imageable(prim)
                if imageable:
                    imageable.MakeInvisible()
            else:
                visibility_attribute.Set("invisible")

        except Exception as e:
            print(f"Warning: Failed to hide prim {prim_path}: {e}")

    def _setup_physics(self):
        """Configure physics properties (rigid type, mass) from instance config."""
        if self.mass <= 0:
            self.mass = 0.05
        self.set_mass(self.mass)

        if self._default_linear_velocity is not None or self._default_angular_velocity is not None:
            self.set_default_state(
                linear_velocity=self._default_linear_velocity,
                angular_velocity=self._default_angular_velocity,
            )
        if self.physics_material is not None:
            self.apply_physics_material(physics_material=self.physics_material)

    def apply_saved_pose(self):
        """Apply the saved eval-layout pose and clear velocities."""
        self.set_local_pose(translation=self.default_pos, orientation=self.default_ori)
        self.set_local_scale(np.array(self.scale))
        self._apply_default_velocities()

    def relocate_offscreen(self):
        """Move this object far away so stale prims do not affect the next layout."""
        _FAR_CENTER = (100000.0, 100000.0, 100000)
        _FAR_JITTER = 1000.0
        far_pos = (
            _FAR_CENTER[0] + random.uniform(-_FAR_JITTER, _FAR_JITTER),
            _FAR_CENTER[1] + random.uniform(-_FAR_JITTER, _FAR_JITTER),
            _FAR_CENTER[2] + random.uniform(-_FAR_JITTER, _FAR_JITTER),
        )
        self.set_local_pose(translation=far_pos, orientation=self.default_ori)
        self.set_local_scale(np.array(self.scale))
        self._apply_default_velocities()

    def initialize(self):
        self.physics_sim_view = SimulationManager.get_physics_sim_view()
        super().initialize(physics_sim_view=self.physics_sim_view)

    def _apply_default_velocities(self):
        """Re-apply default linear/angular velocity if configured."""
        if self._default_linear_velocity is not None:
            self.set_linear_velocity(torch.tensor(self._default_linear_velocity))
        if self._default_angular_velocity is not None:
            self.set_angular_velocity(torch.tensor(self._default_angular_velocity))

    def validate_reset_config(self, inst_config, usd_path):
        """A pooled actor keeps its original USD, geometry and material properties."""
        for field, current, requested in (
            ("USD reference", self.usd_path, usd_path),
            ("scale", tuple(self.scale), tuple(inst_config.get("scale", (1, 1, 1)))),
            ("physics", self.physics_config, inst_config.get("physics", {})),
            ("visual", self.visual_config, inst_config.get("visual", {})),
            ("type", self.instance_config.get("type"), inst_config.get("type")),
        ):
            if current != requested:
                raise ValueError(f"Shared reset cannot change {field} for pooled prim {self.prim_path}")

    def rebind_saved_layout(self, inst_config):
        """Refresh layout defaults for this prim while keeping its current physics state."""
        self.instance_config = inst_config
        self.visual_config = inst_config.get("visual", {})
        self.physics_config = inst_config.get("physics", {})
        self.default_pos = inst_config.get("default_pos", (0.0, 0.0, 0.0))
        self.default_ori = inst_config.get("default_ori", (1.0, 0.0, 0.0, 0.0))
        self.set_default_state(
            position=np.asarray(self.default_pos, dtype=np.float32)
            + np.asarray(self.env_origin, dtype=np.float32),
            orientation=np.asarray(self.default_ori, dtype=np.float32),
        )

    def _set_pooled_visual_active(self, active):
        if self._pooled_geometry == "inactive_visual" and self._pooled_visual.IsActive() != active:
            if not self._pooled_visual.SetActive(active):
                raise RuntimeError(f"Failed to set visual activity at {self._pooled_visual.GetPath()}")

    def park_for_reset(self):
        """Keep a pooled bottle away from active collision and camera space."""
        position = np.array(self.env_origin, dtype=np.float32)
        position[2] += 1000.0 + 10.0 * self.model_id
        self.set_world_pose(position=position)
        self._apply_default_velocities()
        self._rigid_prim_view.disable_gravities()
        self._rigid_prim_view.disable_rigid_body_physics()
        UsdGeom.Imageable(self.stage.GetPrimAtPath(self.prim_path)).MakeInvisible()
        self._set_pooled_visual_active(False)

    def activate_for_reset(self):
        """Restore pooled bottle visibility and gravity before state restore."""
        self._set_pooled_visual_active(True)
        self._rigid_prim_view.enable_rigid_body_physics()
        self._rigid_prim_view.enable_gravities()
        if self.visible:
            UsdGeom.Imageable(self.stage.GetPrimAtPath(self.prim_path)).MakeVisible()

    def destroy(self):
        self._rigid_prim_view.disable_gravities()
        self._geometry_prim_view.disable_collision()
        self._rigid_prim_view.set_visibilities([False])
        self._geometry_prim_view.set_visibilities([False])
        self.hide_prim(self._prim_path)
