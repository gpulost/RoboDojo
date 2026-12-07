"""Bounded native GPU fixture for reversible gravity changes on laptop links.

This is a separate fixture, not the recorded policy-action replay.  It fails
closed if the engine does not preserve the articulation view or if live gravity
and collision behavior do not match the independently reset control actor.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import traceback

import numpy as np
from isaacsim import SimulationApp


def vector(value):
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value, dtype=float).reshape(-1)


def require(value, message):
    if not value:
        raise RuntimeError(message)


def fixture_prim_path(index, name):
    # ArticulationObject requires an env_<integer> component in each prim path.
    return f"/World/envs/env_{index}/laptop/{name}"


def main(args):
    app = SimulationApp({"headless": True})
    try:
        import torch
        from isaacsim.core.api import World
        from omni.physx import get_physx_interface, get_physx_simulation_interface
        from pxr import Usd, UsdPhysics

        from env.scene_manager.objects.articulation import ArticulationObject
        from robodojo_runtime.articulation_drives import disable_articulation_sleep, read_drives
        from robodojo_runtime.parked_articulation_gravity import ParkedArticulationGravity

        require(hashlib.sha256(args.asset.read_bytes()).hexdigest() == args.asset_sha256,
                "Laptop asset bytes changed")
        world = World(backend="torch", device="cpu", stage_units_in_meters=1.,
                      physics_dt=1 / 120., rendering_dt=1 / 60.)
        world.get_physics_context().enable_gpu_dynamics(True)
        interface = get_physx_interface()
        interface.overwrite_gpu_setting(1)
        require(interface.get_overwrite_gpu_setting() == 1, "GPU PhysX override not active")
        world.scene.add_default_ground_plane()
        stage = world.stage
        actors = {}
        for index, (name, x) in enumerate((("candidate", -4.), ("control", 0.), ("peer", 4.))):
            path = fixture_prim_path(index, name)
            actors[name] = ArticulationObject(
                prim_path=path, usd_path=str(args.asset), inst_config={}, env_origin=torch.zeros(3),
                default_pos=(x, 0., 2.), default_ori=(1., 0., 0., 0.), scale=(1., 1., 1.))
        sleep_attrs = disable_articulation_sleep(stage)
        require(len(sleep_attrs) == 3, "Unexpected fixture articulation inventory")
        world.reset()
        for obj in actors.values():
            obj.initialize(update_app=False)

        candidate, control, peer = (actors[k] for k in ("candidate", "control", "peer"))
        def pose(obj):
            p, q = obj.get_world_pose()
            return vector(p), vector(q)

        def state(obj):
            p, q = pose(obj)
            return {"p": p, "q": q, "joint": vector(obj.get_joint_positions()),
                    "joint_velocity": vector(obj.get_joint_velocities()),
                    "linear": vector(obj.get_linear_velocity()), "angular": vector(obj.get_angular_velocity())}

        def same(a, b):
            return all(np.allclose(a[k], b[k], atol=1e-6, rtol=0) for k in a)

        body_attrs = [p.GetAttribute("physxRigidBody:disableGravity")
                      for p in Usd.PrimRange(stage.GetPrimAtPath(candidate.usd_prim_path))
                      if p.HasAPI(UsdPhysics.RigidBodyAPI)]
        require([a.Get() for a in body_attrs] == [False, True], "Unexpected authored laptop gravity")
        collisions = [UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr()
                      for p in Usd.PrimRange(stage.GetPrimAtPath(candidate.usd_prim_path))
                      if p.HasAPI(UsdPhysics.CollisionAPI)]
        collision_before = [attr.Get() for attr in collisions]
        require(collisions and any(collision_before), "Fixture has no active collision geometry")
        # Keep one existing local opinion while the other remains inherited.
        body_attrs[0].Set(False)
        target = stage.GetEditTarget()
        layer = target.GetLayer()
        path = target.MapToSpecPath(body_attrs[0].GetPath())
        original_local = layer.GetPropertyAtPath(path).GetInfo("default")
        peer_before = state(peer)
        candidate_before = state(candidate)
        control_before = state(control)
        native_view = candidate._articulation_view._physics_view
        drive_before = read_drives(native_view)
        helper = ParkedArticulationGravity()
        tick = int(world.current_time_step_index)
        helper.park(candidate)
        get_physx_simulation_interface().flush_changes()
        require(int(world.current_time_step_index) == tick and same(peer_before, state(peer))
                and same(control_before, state(control)), "Parking advanced physics or mutated a peer")
        require([x["current"] for x in helper.audit(candidate, active=False)] == [True, True],
                "Parked link gravity readback differs")
        for _ in range(120):
            world.step(render=False)
        parked_z = float(pose(candidate)[0][2])
        control_z = float(pose(control)[0][2])
        require(abs(parked_z - candidate_before["p"][2]) < 0.05
                and control_before["p"][2] - control_z > 0.20,
                "GPU simulation did not distinguish disabled gravity from the falling control")

        peer_before_restore = state(peer)
        tick = int(world.current_time_step_index)
        helper.activate(candidate)
        candidate.apply_saved_pose(update_app=False)
        control.apply_saved_pose(update_app=False)
        get_physx_simulation_interface().flush_changes()
        require(int(world.current_time_step_index) == tick and same(peer_before_restore, state(peer)),
                "Activation or reset advanced physics or changed the peer")
        require(candidate._articulation_view._physics_view is native_view,
                "Native articulation view changed during activation")
        require([x["current"] for x in helper.audit(candidate, active=True)] == [False, True]
                and layer.GetPropertyAtPath(path).GetInfo("default") == original_local
                and [attr.Get() for attr in collisions] == collision_before,
                "Original authored gravity was not restored")
        restored = read_drives(native_view)
        require(all(torch.equal(restored[k], drive_before[k]) for k in drive_before),
                "Articulation drive commands changed after reset")
        a, b = state(candidate), state(control)
        require(np.allclose(a["p"][2:], b["p"][2:], atol=1e-5, rtol=0)
                and np.allclose(a["joint"], b["joint"], atol=1e-5, rtol=0)
                and np.allclose(a["linear"], b["linear"], atol=1e-5, rtol=0)
                and np.allclose(a["joint_velocity"], b["joint_velocity"], atol=1e-5, rtol=0),
                "Active saved root or joint state differs from control")
        samples = []
        for i in range(240):
            world.step(render=False)
            if i in (29, 59, 119, 179, 239):
                a, b = state(candidate), state(control)
                require(np.isfinite(a["p"]).all() and np.isfinite(b["p"]).all(), "Invalid active transform")
                samples.append({"step": i + 1, "candidate_z": float(a["p"][2]),
                                "control_z": float(b["p"][2]),
                                "max_joint_delta": float(np.max(np.abs(a["joint"] - b["joint"])))})
        require(max(abs(v["candidate_z"] - v["control_z"]) for v in samples) < 0.02
                and max(v["max_joint_delta"] for v in samples) < 0.05,
                "Restored active motion diverged from the independent control")
        require(-0.1 < samples[-1]["candidate_z"] < 0.5 and -0.1 < samples[-1]["control_z"] < 0.5,
                "Active actors did not remain on the collision ground")
        result = {"status": "passed", "gpu_dynamics_override": 1, "asset_sha256": args.asset_sha256,
                  "original_gravity": [False, True], "parked_gravity": [True, True],
                  "restored_gravity": [False, True], "no_physics_tick_on_park_or_activate": True,
                  "peer_state_unchanged_without_tick": True, "native_view_unchanged": True,
                  "drive_commands_restored": True, "parked_z": parked_z, "falling_control_z": control_z,
                  "active_collision_motion_samples": samples}
        args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        world.stop()
        World.clear_instance()
        app.close(wait_for_replicator=False, skip_cleanup=False)
    except Exception:
        traceback.print_exc()
        sys.stderr.flush()
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asset", type=Path, required=True)
    parser.add_argument("--asset-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    main(parser.parse_args())
