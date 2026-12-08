"""Exercise the real vendored methods with mock views, without Isaac imports."""
import ast
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch

from robodojo_runtime.native_initial_joint_state import initialize_preserving_initial_joints


ROOT = Path(__file__).resolve().parents[1] / "robodojo_runtime/_source/env/scene_manager"


def methods(path, cls, names, base, scope):
    tree = ast.parse(path.read_text())
    original = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == cls)
    found = [node for node in original.body if isinstance(node, ast.FunctionDef) and node.name in names]
    assert {node.name for node in found} == set(names)
    klass = ast.ClassDef(name="Subject", bases=[ast.Name(id="Base", ctx=ast.Load())],
                         keywords=[], body=found, decorator_list=[])
    module = ast.fix_missing_locations(ast.Module(body=[klass], type_ignores=[]))
    scope = {**scope, "Base": base}
    exec(compile(module, str(path), "exec"), scope)
    return scope["Subject"]


def test_native_pending_reinitialization_preserves_original_and_rigid_init():
    class Actor:
        def __init__(self):
            self.current = np.array([-1.9])
            self.calls = 0

        def initialize(self):
            self.calls += 1
            self.initial_joint_positions = self.current

    class Rigid:
        calls = 0

        def initialize(self):
            self.calls += 1

    scene_type = methods(ROOT / "scene_manager.py", "SceneManager", {"post_init", "reload_envs"},
                         object, {"ArticulationObject": Actor, "torch": torch, "Sequence": list})
    actor, rigid = Actor(), Rigid()
    scene = scene_type()
    scene.num_envs, scene.device = 1, "cpu"
    scene._native_benchmark_laptop_rebind = True
    scene._rigid_and_dynamic_objects = [{"rigid": rigid}]
    scene._articulation_objects = [{"laptop": actor}]
    scene.pending_initialization = [actor, rigid]
    scene._background, scene.setup_scene, scene._tables = None, True, [None]
    scene._set_env_seed = lambda lane: None
    scene.reload_env_scene = lambda lane: None
    scene.relocate_stale_objects = lambda lane: None
    scene.sim = NS(sim_step=lambda: None)
    scene.post_init()
    actor.current[0] = -1.0
    scene.reload_envs([0])
    assert actor.calls == rigid.calls == 2
    assert actor.initial_joint_positions.tolist() == [-1.9]
    assert scene.pending_initialization == []


@pytest.mark.parametrize("reuse,update_app", [(False, False), (True, True)])
def test_capture_freezes_buffer_and_reused_actor_restores_velocity_and_drives(reuse, update_app):
    class Base:
        def initialize(self, physics_sim_view):
            self._articulation_view = NS(_physics_view=self.view)

    app = NS(updates=0)
    app.update = lambda: setattr(app, "updates", app.updates + 1)
    def read_drives(view):
        return {key: value.clone() for key, value in view.drives.items()}
    def restore_drives(view, drives):
        view.drives = {key: value.clone() for key, value in drives.items()}
    scope = {"SimulationManager": NS(get_physics_sim_view=lambda: object()), "torch": torch,
             "read_drives": read_drives, "restore_drives": restore_drives,
             "omni": NS(kit=NS(app=NS(get_app=lambda: app))),
             "UsdGeom": NS(Imageable=lambda prim: None), "np": np}
    actor_type = methods(ROOT / "objects/articulation.py", "ArticulationObject",
                         {"initialize", "apply_saved_pose"}, Base, scope)
    actor = actor_type()
    actor.buffer = torch.tensor([-1.9])
    actor.dof_properties = {"upper": np.array([0.0]), "lower": np.array([-2.0])}
    actor.view = NS(drives={"position_targets": torch.tensor([[0.3]]),
                            "velocity_targets": torch.tensor([[0.4]]),
                            "actuation_forces": torch.tensor([[0.5]])})
    actor.get_current_joint_positions = lambda: actor.buffer
    def place(value):
        actor.placed = value.clone()
        # Model the native setter's target update observed in the GPU trace.
        actor.view.drives["position_targets"] = value.reshape(1, -1).clone()
    actor.set_current_joint_positions = place
    actor.set_joint_velocities = lambda value: setattr(actor, "velocity", value.clone())
    actor.set_local_pose = lambda pos, ori: None
    actor.set_local_scale = lambda scale: None
    actor._apply_default_velocities = lambda: None
    actor.default_pos, actor.default_ori, actor.init_scale = [0, 0, 0], [1, 0, 0, 0], [1, 1, 1]
    actor.prim, actor.visual_cfg = object(), {}
    if reuse:
        initialize_preserving_initial_joints(actor)
    else:
        actor.initialize(update_app=False)
    actor.buffer[0] = -1.0
    actor.view.drives["position_targets"][0, 0] = 0.8
    actor.view.drives["velocity_targets"][0, 0] = 0.9
    actor.view.drives["actuation_forces"][0, 0] = 1.0
    if reuse:
        initialize_preserving_initial_joints(actor)
    actor.apply_saved_pose(update_app=update_app)
    assert actor.placed.item() == pytest.approx(-1.9)
    assert actor.velocity.item() == 0.0
    assert actor.view.drives["position_targets"].item() == pytest.approx(-1.9 if reuse else 0.3)
    assert actor.view.drives["velocity_targets"].item() == pytest.approx(0.4)
    assert actor.view.drives["actuation_forces"].item() == pytest.approx(0.5)
    assert app.updates == (3 if reuse else 0)


def test_non_reuse_native_placement_retains_existing_dynamics_and_app_update():
    app = NS(updates=0)
    app.update = lambda: setattr(app, "updates", app.updates + 1)
    actor_type = methods(ROOT / "objects/articulation.py", "ArticulationObject",
                         {"apply_saved_pose"}, object,
                         {"torch": torch, "np": np,
                          "UsdGeom": NS(Imageable=lambda prim: None),
                          "restore_drives": lambda *_: pytest.fail("unexpected drive restore")})
    actor = actor_type()
    actor.initial_joint_positions = torch.tensor([-1.9])
    actor.set_current_joint_positions = lambda value: setattr(actor, "placed", value.clone())
    actor.set_joint_velocities = lambda value: pytest.fail("unexpected velocity reset")
    actor.set_local_pose = lambda pos, ori: None
    actor.set_local_scale = lambda scale: None
    actor._apply_default_velocities = lambda: None
    actor.default_pos, actor.default_ori, actor.init_scale = [0, 0, 0], [1, 0, 0, 0], [1, 1, 1]
    actor.prim, actor.visual_cfg, actor.app = object(), {}, app
    actor.apply_saved_pose()
    assert actor.placed.item() == pytest.approx(-1.9)
    assert app.updates == 1
