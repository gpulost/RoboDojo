"""Bind saved layouts to lane-owned native scene wrappers without stepping the World."""

from collections import defaultdict
from copy import deepcopy
import random

import numpy as np
from omegaconf import DictConfig
from pxr import UsdGeom

from env.scene_manager.objects.articulation import ArticulationObject
from robodojo_runtime.articulation_drives import read_drives
from robodojo_runtime.layout_pool import FIXTURE_TYPES, OBJECT_TYPES, fixture_key, iter_slots
from robodojo_runtime.rotations import ROTATION_TOLERANCE_RAD, rotation_error_radians
from utils.path import deep_resolve_paths


class SharedLayoutBindings:
    def __init__(self, scene, catalog, *, pause_parked_articulation_gravity=False):
        self.scene = scene
        self.catalog = catalog
        if type(pause_parked_articulation_gravity) is not bool:
            raise ValueError("pause_parked_articulation_gravity must be boolean")
        if pause_parked_articulation_gravity:
            from robodojo_runtime.parked_articulation_gravity import ParkedArticulationGravity
            self.parked_articulation_gravity = ParkedArticulationGravity()
        else:
            self.parked_articulation_gravity = None
        self.objects = [{} for _ in range(scene.num_envs)]
        self.fixtures = [{} for _ in range(scene.num_envs)]
        self.active = [set() for _ in range(scene.num_envs)]
        self.active_fixtures = [{} for _ in range(scene.num_envs)]
        self.gravity_schema_additions = [[] for _ in range(scene.num_envs)]

    def prepare_gravity_before_play(self, lane):
        if self.parked_articulation_gravity is not None:
            from robodojo_runtime.parked_articulation_gravity import prepare_gravity_schema_before_play
            self.gravity_schema_additions[lane] = prepare_gravity_schema_before_play(self.scene, lane)

    def spawn_fixtures(self, lane):
        """Create all colliders before the resident PhysX scene starts."""
        scene = self.scene
        manager = scene.layout_manager
        raw = manager.saved_layouts[lane]
        for kind in FIXTURE_TYPES:
            select = getattr(manager, f"select_{kind.lower()}")
            for index, (key, source) in enumerate(self.catalog.fixtures[kind].items()):
                if kind in raw and key == fixture_key(raw[kind]):
                    config = scene.config[f"env{lane}"][kind]
                else:
                    config = DictConfig(select(lane, deepcopy(source)))
                fixture = scene.create_saved_fixture(kind, config)
                if kind == "Light":
                    paths = {name: (row["prim_path"], row["inst_name"]) for name, row in config.items()}
                    xforms = [light.xform_prim for light in fixture]
                else:
                    paths = (config["prim_path"], config["inst_name"])
                    xforms = [fixture.geometry_prim if kind == "Ground" else fixture]
                transforms = []
                for xform in xforms:
                    position, orientation = xform.get_local_pose()
                    transforms.append((xform, position, orientation))
                    self._show_fixture(xform, False, index)
                self.fixtures[lane][kind, key] = (paths, fixture, transforms, index)

    @staticmethod
    def _show_fixture(xform, visible, index, position=None, orientation=None):
        if visible:
            xform.set_local_pose(translation=position, orientation=orientation)
        else:
            xform.set_local_pose(translation=np.array([0., 0., -20000. - index * 100.]))
        xform.set_visibility(visible)

    def _select_fixtures(self, lane, layout):
        scene = self.scene
        selected = {kind: fixture_key(layout[kind]) for kind in FIXTURE_TYPES if kind in layout}
        old = self.active_fixtures[lane]
        for kind, key in old.items():
            if selected.get(kind) != key:
                _, _, transforms, index = self.fixtures[lane][kind, key]
                for xform, _, _ in transforms:
                    self._show_fixture(xform, False, index)
        paths = {}
        for kind, key in selected.items():
            paths[kind], fixture, transforms, index = self.fixtures[lane][kind, key]
            if old.get(kind) != key:
                for xform, position, orientation in transforms:
                    self._show_fixture(xform, True, index, position, orientation)
            if kind == "Ground":
                scene._grounds[lane] = [fixture]
            elif kind == "Light":
                scene._lights[lane] = fixture
            elif kind == "Room":
                scene._rooms[lane] = fixture
            elif kind == "Table":
                scene._tables[lane] = fixture
        if "Table" not in selected:
            scene._tables[lane] = None
        if "Room" not in selected:
            scene._rooms[lane] = None
        if "Ground" not in selected:
            scene._grounds[lane] = []
        if "Light" not in selected:
            scene._lights[lane] = []
        self.active_fixtures[lane] = selected
        return paths

    def initialize(self):
        scene = self.scene
        for obj in scene.pending_initialization:
            if isinstance(obj, ArticulationObject):
                obj.initialize(update_app=False)
            else:
                obj.initialize()
        scene.pending_initialization.clear()
        manager = scene.layout_manager
        for lane in range(scene.num_envs):
            config = scene.config[f"env{lane}"]
            # Slots use the original saved properties, before native path expansion.
            raw = manager.saved_layouts[lane]
            offsets = defaultdict(int)
            for index, (slot, _) in enumerate(iter_slots(raw)):
                kind, category = slot[:2]
                record = config[kind][category][offsets[kind, category]]
                offsets[kind, category] += 1
                path, name = record["prim_path"], record["inst_name"]
                collection = scene._get_object_collections_by_type(kind.lower())[kind.lower()][lane]
                if name not in collection:
                    raise RuntimeError(f"Native backend did not create requested {kind} object {path}")
                obj = collection.pop(name)
                self.objects[lane][slot] = ((path, name), obj, index)
                if kind == "Rigid":
                    scene._shared_rigid_pool[lane][slot] = obj
                self._park(kind, obj, index)
            manager.clear_layout_state([lane])
            manager.set_saved_layout(lane, {})
            scene.config[f"env{lane}"] = {}
        lanes = range(scene.num_envs)
        if any(obj.child_bodies for lane in lanes for obj, _ in self._dynamic_slots(lane)):
            # Finish the cold USD placements before parking the native actors.
            from omni.physx import get_physx_simulation_interface
            get_physx_simulation_interface().flush_changes()
            self.reset_dynamic_bodies(lanes)

    def _park(self, kind, obj, index):
        if kind == "Rigid":
            obj.park_for_reset()
            return
        far = np.array([0., 0., -1000. - index * 10.], dtype=np.float32)
        if kind in ("Garment", "Fluid"):
            obj.set_particle_simulation(False)
        elif kind == "Articulation":
            if self.parked_articulation_gravity is not None:
                self.parked_articulation_gravity.park(obj)
            obj.set_world_pose(position=far + obj.env_origin.detach().cpu().numpy())
        else:
            obj.set_local_pose(translation=far)
        root = obj.stage.GetPrimAtPath(obj.usd_prim_path)
        if kind == "Dynamic":
            for body in obj.child_bodies:
                body.restore_usd()
        UsdGeom.Imageable(root).MakeInvisible()

    @staticmethod
    def _array(value):
        if hasattr(value, "detach"):
            value = value.detach().cpu().numpy()
        return np.array(value, copy=True)

    def _dynamic_slots(self, lane):
        for slot, (_, obj, _) in self.objects[lane].items():
            if slot[0] == "Dynamic":
                yield obj, slot in self.active[lane]

    def reset_dynamic_bodies(self, lanes):
        cache = UsdGeom.XformCache()
        for lane in lanes:
            for obj, active in self._dynamic_slots(lane):
                root = obj.stage.GetPrimAtPath(obj.usd_prim_path)
                world = cache.GetLocalToWorldTransform(root)
                for body in obj.child_bodies:
                    body.reset(active, world)

    def publish_garment_frames(self, lanes):
        garments = [self.objects[lane][slot][1] for lane in lanes for slot in self.active[lane]
                    if slot[0] == "Garment"]
        if garments:
            from omni.physx import get_physx_simulation_interface
            for obj in garments:
                obj.publish_saved_frame()
            get_physx_simulation_interface().flush_changes()

    def dynamic_child_states(self):
        states = []
        for lane in range(self.scene.num_envs):
            bodies = [dict(active=active, expected_pose_xyzw=body.expected_pose.tolist(),
                           expected_velocity=body.expected_velocity.tolist(),
                           expected_simulation_disabled=body.expected_disabled, **body.read())
                      for obj, active in self._dynamic_slots(lane) for body in obj.child_bodies]
            bodies.sort(key=lambda body: body["path"])
            active_count = sum(body["active"] for body in bodies)
            states.append(dict(active_count=active_count, parked_count=len(bodies) - active_count, bodies=bodies))
        return states

    def articulation_gravity_states(self):
        if self.parked_articulation_gravity is None:
            return []
        result = []
        for lane, pool in enumerate(self.objects):
            for slot, (_, obj, _) in pool.items():
                if slot[0] == "Articulation":
                    active = slot in self.active[lane]
                    result.append({"lane": lane, "root": obj.usd_prim_path, "active": active,
                                   "links": self.parked_articulation_gravity.audit(obj, active=active)})
        return result

    def verify_saved_poses(self, lanes):
        """Check placed native wrappers after USD and PhysX publish the reset."""
        for lane in lanes:
            for obj, _ in self._dynamic_slots(lane):
                for body in obj.child_bodies:
                    body.verify(lane)
            for slot in self.active[lane]:
                kind = slot[0]
                if kind == "Rigid":
                    continue
                (_, name), obj, _ = self.objects[lane][slot]
                checks = []
                if kind == "Fluid":
                    transform = obj.point_instancer.GetLocalTransformation()
                    pos = transform.ExtractTranslation()
                    expected_pos = obj.init_pos
                    checks.extend((("particle_positions", obj.get_particle_positions()[0], obj.init_particle_positions),
                                   ("particle_velocities", obj.point_instancer.GetVelocitiesAttr().Get(), obj.init_particle_velocities)))
                else:
                    if kind == "Garment":
                        pos, rot = obj.get_world_pose()
                        expected_pos = np.asarray(getattr(obj, "_reset_pos", obj.init_pos)) + obj.env_origin
                        expected_rot = getattr(obj, "_reset_ori", obj.init_ori)
                        mesh = UsdGeom.Mesh.Get(obj.stage, obj.mesh_prim_path)
                        expected_points = getattr(obj, "_reset_points", obj.initial_points_positions)
                        checks.append(("mesh_points", mesh.GetPointsAttr().Get(), expected_points))
                    else:
                        pos, rot = obj.get_local_pose()
                        expected_pos, expected_rot = obj.default_pos, obj.default_ori
                    quat = self._array(rot)
                    target = np.array(expected_rot, dtype=float)
                    target /= np.linalg.norm(target)
                    checks.append(("orientation", quat, target if np.dot(quat, target) >= 0 else -target))
                    if kind == "Articulation":
                        velocities = self._array(obj.get_joint_velocities())
                        drives = read_drives(obj._articulation_view._physics_view)
                        checks.extend((field, value, obj.initial_drives[field]) for field, value in drives.items())
                        checks.extend((("root_linear_velocity", obj.get_linear_velocity(), obj._default_linear_velocity),
                                       ("root_angular_velocity", obj.get_angular_velocity(), obj._default_angular_velocity)))
                        checks.extend((("joint_positions", obj.get_joint_positions(), obj.initial_joint_positions),
                                       ("joint_velocities", velocities, np.zeros_like(velocities))))
                checks.append(("position", pos, expected_pos))
                for field, actual, expected in checks:
                    actual = self._array(actual)
                    expected = self._array(expected)
                    equal = (actual.shape == expected.shape and
                             (rotation_error_radians(actual, expected) <= ROTATION_TOLERANCE_RAD
                              if field == "orientation" else np.allclose(actual, expected, atol=1e-5, rtol=0)))
                    if not equal:
                        raise RuntimeError(
                            f"Saved {kind} {field} diverged in lane {lane}: {name}; "
                            f"actual{actual.shape}={np.array2string(actual, precision=9, threshold=8)}, "
                            f"expected{expected.shape}={np.array2string(expected, precision=9, threshold=8)}"
                        )

    def snapshot(self, lane):
        """Read non-rigid peer state for the first live partial reset audit."""
        values = {}
        for obj, _ in self._dynamic_slots(lane):
            for body in obj.child_bodies:
                state = body.read()
                for key in ("pose_xyzw", "velocity", "simulation_disabled"):
                    values[body.path, key] = np.asarray(state[key])
                for key, value in state["surface"].items():
                    values[body.path, key] = np.asarray(value)
        for slot in self.active[lane]:
            kind = slot[0]
            if kind == "Rigid":
                continue  # Read from the PhysX rigid view by the World state audit.
            _, obj, _ = self.objects[lane][slot]
            if kind == "Fluid":
                components = (obj.get_particle_positions()[0], obj.point_instancer.GetVelocitiesAttr().Get())
            else:
                components = tuple(obj.get_world_pose())
                if kind == "Articulation":
                    components += (obj.get_joint_positions(), obj.get_joint_velocities(),
                                   obj.get_linear_velocity(), obj.get_angular_velocity())
                    components += tuple(read_drives(obj._articulation_view._physics_view).values())
                elif kind == "Garment":
                    mesh = UsdGeom.Mesh.Get(obj.stage, obj.mesh_prim_path)
                    components += (mesh.GetPointsAttr().Get(), mesh.GetVelocitiesAttr().Get())
            for i, value in enumerate(components):
                if value is not None:
                    values[slot, i] = self._array(value)
        return values

    def install_settled_cloth(self, lane, state):
        """Install one identity-checked native cloth state into one active lane."""
        garments = [self.objects[lane][slot][1] for slot in self.active[lane] if slot[0] == "Garment"]
        if len(garments) != 1:
            raise RuntimeError("Settled cloth restore requires exactly one active garment")
        garments[0].install_settled_particles(state)

    def reload(self, lanes, layouts):
        scene = self.scene
        manager = scene.layout_manager
        for lane, layout in zip(lanes, layouts, strict=True):
            selected = dict(iter_slots(layout))
            for obj, _ in self._dynamic_slots(lane):
                for body in obj.child_bodies:
                    body.enable_for_placement()
            active = self.active[lane]
            pool = self.objects[lane]
            for slot in active - selected.keys():
                _, obj, index = pool[slot]
                self._park(slot[0], obj, index)
            object_paths = defaultdict(list)
            for slot in selected:
                object_paths[slot[:2]].append(pool[slot][0])
            fixture_paths = self._select_fixtures(lane, layout)
            manager.set_saved_layout(lane, layout)
            # Native fixture processing can consume Python or numpy randomness.
            # It runs on the World owner thread and must leave peer streams intact.
            py_state, np_state = random.getstate(), np.random.get_state()
            try:
                seed = scene._seeds_per_env[lane]
                random.seed(seed)
                np.random.seed(seed)
                config = manager.load_saved_layout(lane, reseed=False, object_paths=object_paths,
                                                   fixture_paths=fixture_paths)
            finally:
                random.setstate(py_state)
                np.random.set_state(np_state)
            scene.config[f"env{lane}"] = config
            config = scene.config[f"env{lane}"]
            collections = scene._get_object_collections_by_type(None)
            for kind in OBJECT_TYPES:
                collections[kind.lower()][lane].clear()
            offsets = defaultdict(int)
            for slot in selected:
                kind, category = slot[:2]
                (_, name), obj, _ = pool[slot]
                if kind == "Articulation" and slot not in active and self.parked_articulation_gravity is not None:
                    self.parked_articulation_gravity.activate(obj)
                record = config[kind][category][offsets[kind, category]]
                offsets[kind, category] += 1
                deep_resolve_paths(record)
                collections[kind.lower()][lane][name] = obj
                if kind == "Rigid":
                    obj.rebind_saved_layout(record)
                    if slot not in active:
                        obj.activate_for_reset()
                else:
                    obj.instance_config = record
                    # USD xform setters may preserve rounded source values (e.g. 0.707).
                    # Supply a unit quaternion to every backend that writes a saved rotation.
                    orientation = np.asarray(record["default_ori"], dtype=np.float64)
                    unit_orientation = (orientation / np.linalg.norm(orientation)).tolist()
                    if kind in ("Garment", "Fluid"):
                        obj.init_pos = record["default_pos"]
                        obj.init_ori = unit_orientation
                        if kind == "Fluid":
                            obj.set_particle_simulation(True)
                    else:
                        obj.default_pos = record["default_pos"]
                        obj.default_ori = unit_orientation
                    if record.get("visual", {}).get("visible", True):
                        UsdGeom.Imageable(obj.stage.GetPrimAtPath(obj.usd_prim_path)).MakeVisible()
            self.active[lane] = set(selected)
        scene.apply_saved_poses(lanes, settle=False)
        for lane in lanes:
            for obj, _ in self._dynamic_slots(lane):
                for body in obj.child_bodies:
                    body.restore_usd()
