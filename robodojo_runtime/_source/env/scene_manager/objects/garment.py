from isaacsim.core.api.materials.particle_material import ParticleMaterial
from isaacsim.core.api.materials.preview_surface import PreviewSurface
from isaacsim.core.prims import SingleClothPrim, SingleParticleSystem
from isaacsim.core.simulation_manager import SimulationManager
import isaacsim.core.utils.prims as prims_utils
from isaacsim.core.utils.prims import get_prim_at_path, is_prim_path_valid
from isaacsim.core.utils.rotations import quat_to_rot_matrix
from isaacsim.core.utils.stage import add_reference_to_stage, get_current_stage
from isaacsim.core.utils.string import find_unique_string_name
import numpy as np
from omegaconf import DictConfig
from pxr import PhysxSchema, Usd, UsdGeom, UsdShade, Vt
import torch

from robodojo_runtime.cloth_state import verify_particle_placement
from robodojo_runtime.settled_cloth import (
    compute_smooth_normals,
    file_sha256,
    to_lane_state,
    to_mesh_state,
    validate_lane_pose,
)

from robodojo_runtime.mdl_material import bind_verified_material, referenced_material_prim


class GarmentObject(SingleClothPrim):
    """
    GarmentObject class that wraps the Isaac Sim SingleCloth prim functionality.
    This class inherits from the Isaac Sim SingleClothPrim class and can be extended
    to add custom garment-specific behaviors.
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
        primitive_type: str = None,
        pooled: bool = False,
    ):
        """
        Initialize the GarmentObject with position, orientation, and configuration.

        Args:
            prim_path: Path to the prim in the stage
            usd_path: Path to the USD asset file for this object
            inst_config: Configuration dictionary containing object properties
            env_origin: Origin position of the environment
            primitive_type: Type of primitive (only 'Plane' is supported)
        """
        if primitive_type is not None and primitive_type != "Plane":
            raise ValueError(
                f"GarmentObject '{prim_path}' only supports the 'Plane' primitive type, but received '{primitive_type}'"
            )

        # Parse prim path components
        prim_path_parts = prim_path.split("/")
        self.category_name = prim_path_parts[-2]
        self.instance_name = prim_path_parts[-1]
        self.env_name = prim_path_parts[-4]

        # Configuration setup
        self.primitive_type = primitive_type
        self.instance_config = inst_config
        self.stage = get_current_stage()
        self._current_color = None

        self.visual_cfg = self.instance_config.get("visual", {})
        self.physics_cfg = self.instance_config.get("physics", {})

        # Component-specific configurations
        self.inst_garment_cfg = self.physics_cfg.get("garment_config", {})
        self.inst_particle_material_cfg = self.physics_cfg.get("particle_material", {})
        self.inst_particle_system_cfg = self.physics_cfg.get("particle_system", {})

        # USD path configurations
        self.usd_prim_path = prim_path
        self.usd_path = usd_path

        # Initial pose calculation
        self.env_origin = env_origin.detach().cpu().numpy()
        env_id = self._extract_env_id_from_prim_path()
        if env_id is None:
            raise ValueError(f"Could not extract env_id from prim path: {self.usd_prim_path}")
        self.init_pos = default_pos
        self.init_ori = default_ori
        self.init_scale = scale

        if usd_path:
            add_reference_to_stage(usd_path=usd_path, prim_path=self.usd_prim_path)
            self.mesh_prim_path = self._find_first_mesh_in_hierarchy(self.usd_prim_path)
            if self.mesh_prim_path is None:
                raise RuntimeError(
                    f"Could not find a UsdGeom.Mesh prim under the referenced asset at {self.usd_prim_path}"
                )
        else:
            self.mesh_prim_path = self.usd_prim_path

        # Setup particle system
        interaction_flag = self.instance_config.get("interaction_with_fluid", False)
        if interaction_flag:
            self.particle_system_path = f"/Particle_Attribute/{self.env_name}/particle_system"
        else:
            self.particle_system_path = f"/Particle_Attribute/{self.env_name}/garment_particle_system"

        if pooled and not interaction_flag:
            # Mutually exclusive garments may use different PBD materials and system parameters.
            self.particle_system_path = f"/Particle_Attribute/{self.env_name}/{self.instance_name}/garment_particle_system"

        # Initialize or reuse particle system
        if is_prim_path_valid(self.particle_system_path):
            self.particle_system = SingleParticleSystem(prim_path=self.particle_system_path)
        else:
            self.particle_system = SingleParticleSystem(
                prim_path=self.particle_system_path,
                particle_system_enabled=self.inst_particle_system_cfg.get("particle_system_enabled", True),
                enable_ccd=self.inst_particle_system_cfg.get("enable_ccd", True),
                solver_position_iteration_count=self.inst_particle_system_cfg.get(
                    "solver_position_iteration_count", 16
                ),
                max_depenetration_velocity=self.inst_particle_system_cfg.get("max_depenetration_velocity", None),
                global_self_collision_enabled=self.inst_particle_system_cfg.get("global_self_collision_enabled", True),
                non_particle_collision_enabled=self.inst_particle_system_cfg.get(
                    "non_particle_collision_enabled", True
                ),
                contact_offset=self.inst_particle_system_cfg.get("contact_offset", 0.01),
                rest_offset=self.inst_particle_system_cfg.get("rest_offset", 0.0075),
                particle_contact_offset=self.inst_particle_system_cfg.get("particle_contact_offset", 0.01),
                fluid_rest_offset=self.inst_particle_system_cfg.get("fluid_rest_offset", 0.0075),
                solid_rest_offset=self.inst_particle_system_cfg.get("solid_rest_offset", 0.0075),
                wind=self.inst_particle_system_cfg.get("wind", None),
                max_neighborhood=self.inst_particle_system_cfg.get("max_neighborhood", None),
                max_velocity=self.inst_particle_system_cfg.get("max_velocity", None),
            )

        # Setup particle material
        self.particle_material_path = find_unique_string_name(
            self.usd_prim_path + "/particle_material",
            is_unique_fn=lambda x: not is_prim_path_valid(x),
        )
        self.particle_material = ParticleMaterial(
            prim_path=self.particle_material_path,
            adhesion=self.inst_particle_material_cfg.get("adhesion", 0.1),
            adhesion_offset_scale=self.inst_particle_material_cfg.get("adhesion_offset_scale", 0.0),
            cohesion=self.inst_particle_material_cfg.get("cohesion", 0.0),
            particle_adhesion_scale=self.inst_particle_material_cfg.get("particle_adhesion_scale", 0.5),
            particle_friction_scale=self.inst_particle_material_cfg.get("particle_friction_scale", 0.5),
            drag=self.inst_particle_material_cfg.get("drag", 0.0),
            lift=self.inst_particle_material_cfg.get("lift", 0.0),
            friction=self.inst_particle_material_cfg.get("friction", 10.0),
            damping=self.inst_particle_material_cfg.get("damping", 0.0),
            gravity_scale=self.inst_particle_material_cfg.get("gravity_scale", 1.0),
            viscosity=self.inst_particle_material_cfg.get("viscosity", None),
            vorticity_confinement=self.inst_particle_material_cfg.get("vorticity_confinement", None),
            surface_tension=self.inst_particle_material_cfg.get("surface_tension", None),
        )
        super().__init__(
            name=self.usd_prim_path,
            scale=self.init_scale,
            prim_path=self.mesh_prim_path,
            particle_system=self.particle_system,
            particle_material=self.particle_material,
            particle_mass=float(self.inst_garment_cfg.get("particle_mass", 1e-2)),
            self_collision=self.inst_garment_cfg.get("self_collision", True),
            self_collision_filter=self.inst_garment_cfg.get("self_collision_filter", True),
            stretch_stiffness=float(self.inst_garment_cfg.get("stretch_stiffness", 1e8)),
            bend_stiffness=float(self.inst_garment_cfg.get("bend_stiffness", 1000.0)),
            shear_stiffness=float(self.inst_garment_cfg.get("shear_stiffness", 1000.0)),
            spring_damping=float(self.inst_garment_cfg.get("spring_damping", 10.0)),
        )

        # --- Visual Material and Visibility Setup ---
        # Set visibility based on config. self.prim is available from SingleClothPrim.
        visible = self.visual_cfg.get("visible", True)
        if not visible:
            imageable = UsdGeom.Imageable(self.prim)
            imageable.MakeInvisible()

        self._current_color = self.visual_cfg.get("color", None)
        if self._current_color is not None:
            self._apply_color_material(self._current_color)
        else:
            self.visual_usd_path = self.visual_cfg.get("visual_usd_path", None)
            if self.visual_usd_path:
                self._apply_visual_material(self.visual_usd_path)

        # Set initial pose
        self.set_world_pose(position=self.init_pos, orientation=self.init_ori)
        if pooled and self._device == "cpu":
            self._authored_points = np.array(
                UsdGeom.Mesh.Get(self.stage, self.mesh_prim_path).GetPointsAttr().Get(), dtype=np.float32
            )
            if self._authored_points.ndim != 2 or self._authored_points.shape[1:] != (3,) or not self._authored_points.size:
                raise ValueError(f"Invalid rest points for garment {self.mesh_prim_path}")

    def _apply_color_material(self, color):
        """Creates or updates the PreviewSurface material with the specified color."""
        material_path = find_unique_string_name(
            initial_name=f"{self.usd_prim_path}/Looks/color_material",
            is_unique_fn=lambda x: not is_prim_path_valid(x),
        )
        material_prim = get_prim_at_path(material_path)
        if material_prim:
            PreviewSurface(prim_path=material_path).set_color(np.array(color))
        else:
            PreviewSurface(prim_path=material_path, color=torch.tensor(color))
        self._bind_mesh_material(material_path)

    def _bind_mesh_material(self, material_path):
        mesh = get_prim_at_path(self.mesh_prim_path)
        if not mesh:
            raise RuntimeError(f"Cannot bind garment material to missing mesh {self.mesh_prim_path}")
        strength = UsdShade.Tokens.strongerThanDescendants
        bind_verified_material(self.mesh_prim_path, material_path, strength)
        for child in prims_utils.get_prim_children(mesh):
            if child.IsA(UsdGeom.Gprim):
                bind_verified_material(child.GetPath(), material_path, strength)

    def _find_first_mesh_in_hierarchy(self, prim_path: str) -> str:
        """Recursively searches for the first prim of type UsdGeom.Mesh under the given path."""
        start_prim = get_prim_at_path(prim_path)
        if not start_prim:
            return None

        for prim in Usd.PrimRange(start_prim):
            if prim.IsA(UsdGeom.Mesh):
                return prim.GetPath().pathString

        return None

    def initialize(self):
        """
        Initialize the object by capturing initial particle information
        and setting up initial state.
        """
        if hasattr(self, "_authored_points"):
            self.initial_points_positions = self._authored_points
        else:
            self._get_initial_info()

    def reset(self):
        """
        Perform reset by restoring initial particle positions and setting new pose using LayoutManager.

        Args:
            soft: If True, use alternate reset ranges; otherwise use initial ranges
        """
        # Reset particle positions first
        if self._device == "cpu":
            self._prim.GetAttribute("points").Set(Vt.Vec3fArray.FromNumpy(self.initial_points_positions))
        else:
            if hasattr(self, "_cloth_prim_view") and self._cloth_prim_view:
                if isinstance(self.initial_points_positions, np.ndarray):
                    initial_pos_tensor = torch.from_numpy(self.initial_points_positions).to(self._device)
                    if initial_pos_tensor.ndim == 2:
                        initial_pos_tensor = initial_pos_tensor.unsqueeze(0)
                else:
                    initial_pos_tensor = self.initial_points_positions.to(self._device)

                expected_shape_prefix = self._cloth_prim_view.get_world_positions().shape[:-1]
                if initial_pos_tensor.shape[:-1] != expected_shape_prefix:
                    if len(expected_shape_prefix) == 2 and initial_pos_tensor.ndim == 2:
                        initial_pos_tensor = initial_pos_tensor.unsqueeze(0)
                try:
                    self._cloth_prim_view.set_world_positions(initial_pos_tensor)
                except Exception as e:
                    print(f"Error setting world positions in reset for {self._prim_path}: {e}")

    def set_particle_simulation(self, enabled):
        api = PhysxSchema.PhysxParticleAPI(self.stage.GetPrimAtPath(self.mesh_prim_path))
        api.CreateParticleEnabledAttr().Set(enabled)

    def apply_saved_pose(self):
        pooled = hasattr(self, "_authored_points")
        if pooled:
            # A previous lane may have used a settled candidate. Revert to the
            # normal authored state unless the caller installs a new snapshot.
            self._reset_pos = np.array(self.init_pos, dtype=np.float32)
            self._reset_ori = np.array(self.init_ori, dtype=np.float32)
            self._reset_points = self._authored_points.copy()
            self._reset_velocities = np.zeros_like(self._authored_points)
            self.set_particle_simulation(False)
        else:
            self.reset()
        self._set_saved_frame()
        if pooled:
            # PhysX cloth particles live in world space. Their source points
            # are mesh-local and must be submitted under the final mesh xform.
            from omni.physx import get_physx_simulation_interface
            mesh = UsdGeom.Mesh.Get(self.stage, self.mesh_prim_path)
            self._saved_mesh_world = np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(mesh.GetPrim()))
            self._write_rest_points(mesh)
            get_physx_simulation_interface().flush_changes()
            self.set_particle_simulation(True)

    def _set_saved_frame(self):
        base_pos = getattr(self, "_reset_pos", self.init_pos)
        base_ori = getattr(self, "_reset_ori", self.init_ori)
        position = np.array(base_pos, dtype=np.float32) + self.env_origin
        self.set_world_pose(position, base_ori)
        self.set_local_scale(self.init_scale)

    def _write_rest_points(self, mesh):
        points = getattr(self, "_reset_points", self._authored_points)
        velocities = getattr(self, "_reset_velocities", np.zeros_like(points))
        vec_points = Vt.Vec3fArray.FromNumpy(points)
        mesh.GetPointsAttr().Set(vec_points)
        mesh.CreateVelocitiesAttr().Set(Vt.Vec3fArray.FromNumpy(velocities))
        extent = UsdGeom.Mesh.ComputeExtent(vec_points)
        if extent is not None:
            mesh.CreateExtentAttr().Set(extent)
        self._sync_mesh_normals(mesh, points)

    def _sync_mesh_normals(self, mesh, points):
        """Recompute authored USD mesh normals so Hydra frame-0 shading matches settled points."""
        normals_attr = mesh.GetNormalsAttr()
        has_normals = bool(normals_attr and normals_attr.Get() is not None)
        primvar = UsdGeom.PrimvarsAPI(mesh).GetPrimvar("normals")
        has_primvar = bool(primvar and primvar.HasAuthoredValue())
        if not has_normals and not has_primvar:
            return
        face_counts = mesh.GetFaceVertexCountsAttr().Get()
        face_indices = mesh.GetFaceVertexIndicesAttr().Get()
        if face_counts is None or face_indices is None or len(face_counts) == 0 or len(face_indices) == 0:
            return
        orientation = str(mesh.GetOrientationAttr().Get() or UsdGeom.Tokens.rightHanded)
        if has_normals:
            interp = str(mesh.GetNormalsInterpolation() or UsdGeom.Tokens.vertex)
            normals = compute_smooth_normals(
                points, face_counts, face_indices, interpolation=interp, orientation=orientation
            )
            normals_attr.Set(Vt.Vec3fArray.FromNumpy(normals))
        if has_primvar:
            pv_interp = str(primvar.GetInterpolation() or UsdGeom.Tokens.vertex)
            pv_normals = compute_smooth_normals(
                points, face_counts, face_indices, interpolation=pv_interp, orientation=orientation
            )
            if primvar.IsIndexed():
                primvar.BlockIndices()
            primvar.Set(Vt.Vec3fArray.FromNumpy(pv_normals))

    def export_settled_particles(self):
        """Read native CPU-PhysX mesh, pose, and velocity without stepping the scene."""
        if self._device != "cpu":
            raise RuntimeError("Settled cloth export requires CPU PhysX")
        mesh = UsdGeom.Mesh.Get(self.stage, self.mesh_prim_path)
        points, velocities = mesh.GetPointsAttr().Get(), mesh.GetVelocitiesAttr().Get()
        if points is None or velocities is None:
            raise RuntimeError("Native cloth particles or velocities are unavailable")
        frame = np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(mesh.GetPrim()))
        snapshot = to_lane_state(points, velocities, frame, self.env_origin)
        pos_world, ori_world = self.get_world_pose()
        pos_arr = np.asarray(pos_world.detach().cpu().numpy() if hasattr(pos_world, "detach") else pos_world, dtype=np.float64)
        ori_arr = np.asarray(ori_world.detach().cpu().numpy() if hasattr(ori_world, "detach") else ori_world, dtype=np.float64)
        lane_pos, lane_ori = validate_lane_pose(pos_arr - self.env_origin, ori_arr)
        snapshot["lane_pose_pos"] = lane_pos.tolist()
        snapshot["lane_pose_ori"] = lane_ori.tolist()
        snapshot["garment_asset_sha256"] = file_sha256(self.usd_path)
        return snapshot

    def install_settled_particles(self, snapshot):
        """Write only this pooled cloth's settled pose and particles; do not step the World."""
        if self._device != "cpu" or not hasattr(self, "_authored_points"):
            raise RuntimeError("Settled cloth restore requires a pooled CPU-PhysX garment")
        if snapshot.get("garment_asset_sha256") != file_sha256(self.usd_path):
            raise RuntimeError("Native and resident garment assets differ")
        mesh = UsdGeom.Mesh.Get(self.stage, self.mesh_prim_path)
        if "lane_pose_pos" in snapshot or "lane_pose_ori" in snapshot:
            if "lane_pose_pos" not in snapshot or "lane_pose_ori" not in snapshot:
                raise ValueError("Cloth snapshot must include both lane_pose_pos and lane_pose_ori")
            self._reset_pos, self._reset_ori = validate_lane_pose(snapshot["lane_pose_pos"], snapshot["lane_pose_ori"])
        else:
            self._reset_pos = np.array(self.init_pos, dtype=np.float32)
            self._reset_ori = np.array(self.init_ori, dtype=np.float32)
        self._set_saved_frame()
        frame = np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(mesh.GetPrim()))
        restored = to_mesh_state(snapshot, frame, self.env_origin)
        if restored["positions"].shape != self._authored_points.shape:
            raise RuntimeError("Native and resident cloth particle counts differ")
        self._reset_points = restored["positions"]
        self._reset_velocities = restored["velocities"]
        self._saved_mesh_world = frame
        self.set_particle_simulation(False)
        self._write_rest_points(mesh)
        from omni.physx import get_physx_simulation_interface
        get_physx_simulation_interface().flush_changes()
        self.set_particle_simulation(True)

    def publish_saved_frame(self):
        # Check the USD-published coordinates before changing frames. This
        # readback does not independently verify the live solver's state.
        mesh = UsdGeom.Mesh.Get(self.stage, self.mesh_prim_path)
        points = np.asarray(mesh.GetPointsAttr().Get(), dtype=np.float32)
        current_frame = np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(mesh.GetPrim()))
        expected_points = getattr(self, "_reset_points", self._authored_points)
        expected_velocities = getattr(self, "_reset_velocities", np.zeros_like(expected_points))
        verify_particle_placement(self.mesh_prim_path, expected_points, self._saved_mesh_world,
                                  points, current_frame)
        velocities = np.asarray(mesh.GetVelocitiesAttr().Get())
        velocity_world = expected_velocities @ self._saved_mesh_world[:3, :3]
        expected_current = velocity_world @ np.linalg.inv(current_frame[:3, :3])
        if velocities.shape != points.shape or not np.allclose(velocities, expected_current, atol=1e-5, rtol=0):
            raise RuntimeError(f"PhysX cloth velocity failed to reset for {self.mesh_prim_path}")
        self._set_saved_frame()
        self._write_rest_points(mesh)

    def sample_mesh_vertices(self):
        """Return mesh points in world and local space."""
        if self._device == "cpu":
            pos_world, ori_world = self.get_world_pose()
            scale_world = self.get_world_scale()
            mesh_points = self._get_points_pose().detach().cpu().numpy()
            transformed_mesh_points = self.transform_points(
                mesh_points,
                pos_world.detach().cpu().numpy(),
                ori_world.detach().cpu().numpy(),
                scale_world.detach().cpu().numpy(),
            )
        else:
            mesh_points = self._cloth_prim_view.get_world_positions().squeeze(0).detach().cpu().numpy()
            transformed_mesh_points = mesh_points
            pos_world = None
            ori_world = None

        return transformed_mesh_points, mesh_points, pos_world, ori_world

    def _apply_visual_material(self, material_path: str):
        """Apply a visual material to the garment mesh."""
        self.visual_material_path = find_unique_string_name(
            self.usd_prim_path + "/Looks/visual_material",
            is_unique_fn=lambda x: not is_prim_path_valid(x),
        )

        add_reference_to_stage(usd_path=material_path, prim_path=self.visual_material_path)

        self.visual_material_prim = prims_utils.get_prim_at_path(self.visual_material_path)
        self.material_prim = referenced_material_prim(self.visual_material_prim, material_path)
        self.material_prim_path = self.material_prim.GetPath()
        self.visual_material = PreviewSurface(self.material_prim_path)
        self._bind_mesh_material(self.material_prim_path)

    def _extract_env_id_from_prim_path(self):
        """get env_id from prim_path"""
        try:
            parts = self.usd_prim_path.split("/")
            for part in parts:
                if part.startswith("env_"):
                    return int(part.split("_")[1])
        except (ValueError, IndexError):
            pass
        return None

    def _get_initial_info(self):
        """Capture initial particle positions for reset functionality."""
        if self._device == "cpu":
            self.initial_points_positions = self._get_points_pose().detach().cpu().numpy()
        else:
            self.physics_sim_view = SimulationManager.get_physics_sim_view()
            self._cloth_prim_view.initialize(self.physics_sim_view)
            self.initial_points_positions = self._cloth_prim_view.get_world_positions()

    def transform_points(self, points, pos, ori, scale):
        """
        Transform local points to world space using position, orientation, and scale.

        Args:
            points: (N, 3) array of local points
            pos: (3,) position vector
            ori: (4,) quaternion orientation
            scale: Scale factor (numpy array)

        Returns:
            (N, 3) array of transformed points in world space
        """
        ori_matrix = quat_to_rot_matrix(ori)  # Expects numpy array, returns numpy array
        scaled_points = points * scale  # element-wise multiplication if scale is numpy array
        transformed_points = scaled_points @ ori_matrix.T + pos
        return transformed_points

    def get_state(self, is_relative: bool = False) -> dict[str, torch.Tensor]:
        """Return root pose [pos(3), quat(4)] for layout/reward queries."""
        try:
            pos_world, ori_world = self.get_world_pose()

            # Convert to tensors
            if isinstance(pos_world, np.ndarray):
                pos_tensor = torch.tensor(pos_world, dtype=torch.float32)
            elif isinstance(pos_world, torch.Tensor):
                pos_tensor = pos_world.clone().detach().to(dtype=torch.float32)
            else:
                pos_tensor = torch.tensor(pos_world, dtype=torch.float32)

            if isinstance(ori_world, np.ndarray):
                ori_tensor = torch.tensor(ori_world, dtype=torch.float32)
            elif isinstance(ori_world, torch.Tensor):
                ori_tensor = ori_world.clone().detach().to(dtype=torch.float32)
            else:
                ori_tensor = torch.tensor(ori_world, dtype=torch.float32)

            # Ensure correct shapes
            if pos_tensor.ndim == 0:
                pos_tensor = pos_tensor.unsqueeze(0)
            if pos_tensor.shape[0] < 3:
                pos_tensor = torch.cat(
                    [
                        pos_tensor,
                        torch.zeros(3 - pos_tensor.shape[0], dtype=torch.float32),
                    ]
                )
            pos_tensor = pos_tensor[:3]  # Take only first 3 elements

            if ori_tensor.ndim == 0:
                ori_tensor = ori_tensor.unsqueeze(0)
            if ori_tensor.shape[0] < 4:
                ori_tensor = torch.cat(
                    [
                        ori_tensor,
                        torch.zeros(4 - ori_tensor.shape[0], dtype=torch.float32),
                    ]
                )
            ori_tensor = ori_tensor[:4]  # Take only first 4 elements

            # Combine position and orientation into root_pose [pos(3), quat(4)]
            root_pose = torch.cat([pos_tensor, ori_tensor])

            # Apply relative transformation if needed
            if is_relative and hasattr(self, "env_origin"):
                env_origin_tensor = (
                    torch.tensor(self.env_origin, dtype=torch.float32, device=root_pose.device)
                    if isinstance(self.env_origin, np.ndarray)
                    else self.env_origin
                )
                if env_origin_tensor.dim() == 0:
                    env_origin_tensor = env_origin_tensor.unsqueeze(0)
                if env_origin_tensor.shape[0] < 3:
                    env_origin_tensor = torch.cat(
                        [
                            env_origin_tensor,
                            torch.zeros(
                                3 - env_origin_tensor.shape[0],
                                device=env_origin_tensor.device,
                                dtype=torch.float32,
                            ),
                        ]
                    )
                root_pose[:3] -= env_origin_tensor[:3]
        except (AttributeError, RuntimeError, Exception):
            # If get_world_pose fails, return zeros
            root_pose = torch.zeros(7, dtype=torch.float32)

        return {"root_pose": root_pose}
