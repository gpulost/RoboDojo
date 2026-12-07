"""Bounded native GPU fixture for reversible gravity changes on laptop links.

This is a separate fixture, not the recorded policy-action replay.  It fails
closed if the engine does not preserve the articulation view or if live gravity
and collision behavior do not match the independently reset control actor.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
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


def diagnostic(event, **data):
    # Preserve observations even if a later physics assertion fails.
    print("FIXTURE_DIAGNOSTIC " + json.dumps({"event": event, **data}, allow_nan=False), flush=True)


def main(args):
    require(re.fullmatch(r"[a-f0-9]{40}", args.runtime_commit) and
            all(re.fullmatch(r"[a-f0-9]{64}", value) for value in (args.fixture_sha256, args.runtime_archive_sha256)),
            "Invalid sealed runtime identity")
    require(hashlib.sha256(Path(__file__).read_bytes()).hexdigest() == args.fixture_sha256,
            "Fixture source differs from the sealed archive")
    app = SimulationApp({"headless": True})
    try:
        import torch
        from isaacsim.core.api import World
        from omni.physx import get_physx_interface, get_physx_simulation_interface
        from pxr import PhysicsSchemaTools, PhysxSchema, Usd, UsdPhysics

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
        # Contact reporting is diagnostic only; no event is not treated as proof
        # of no contact. All three actors receive the same instrumentation.
        contact_events, contact_errors = [], []
        for obj in actors.values():
            for prim in Usd.PrimRange(stage.GetPrimAtPath(obj.usd_prim_path)):
                if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                    PhysxSchema.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr().Set(0.0)
        sim = get_physx_simulation_interface()
        def on_contacts(headers, _data):
            try:
                for header in headers:
                    contact_events.append({"step": int(world.current_time_step_index),
                                           "actor0": str(PhysicsSchemaTools.intToSdfPath(header.actor0)),
                                           "actor1": str(PhysicsSchemaTools.intToSdfPath(header.actor1)),
                                           "type": str(header.type), "points": int(header.num_contact_data)})
            except Exception as error:
                contact_errors.append(repr(error))
        contact_subscription = sim.subscribe_contact_report_events(on_contacts)
        sleep_attrs = disable_articulation_sleep(stage)
        require(len(sleep_attrs) == 3, "Unexpected fixture articulation inventory")
        world.reset()
        for obj in actors.values():
            obj.initialize(update_app=False)
        # The two controls must not touch the ground before the reset, otherwise
        # their PhysX contact history differs from the parked candidate's.
        setup_tick = int(world.current_time_step_index)
        for name, x in (("candidate", -4.), ("control", 0.), ("peer", 4.)):
            obj = actors[name]
            obj.set_local_pose((x, 0., 10.), (1., 0., 0., 0.))
            obj.set_linear_velocity(torch.zeros(3))
            obj.set_angular_velocity(torch.zeros(3))
            obj.set_joint_velocities(torch.zeros_like(torch.as_tensor(obj.initial_joint_positions)))
        sim.flush_changes()
        require(int(world.current_time_step_index) == setup_tick, "High-start setup advanced physics")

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

        def serial(value):
            return {key: val.tolist() for key, val in value.items()}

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
        require(all(abs(state(obj)["p"][2] - 10.) < 1e-5 for obj in actors.values()), "High-start pose differs")
        native_view = candidate._articulation_view._physics_view
        drive_before = {name: read_drives(obj._articulation_view._physics_view) for name, obj in actors.items()}
        helper = ParkedArticulationGravity()
        tick = int(world.current_time_step_index)
        helper.park(candidate)
        get_physx_simulation_interface().flush_changes()
        require(int(world.current_time_step_index) == tick and same(peer_before, state(peer))
                and same(control_before, state(control)), "Parking advanced physics or mutated a peer")
        require([x["current"] for x in helper.audit(candidate, active=False)] == [True, True],
                "Parked link gravity readback differs")
        park_contact_offset = len(contact_events)
        for _ in range(120):
            world.step(render=False)
        parked_z = float(pose(candidate)[0][2])
        control_z = float(pose(control)[0][2])
        park_contacts = contact_events[park_contact_offset:]
        diagnostic("parked", initial_candidate_z=float(candidate_before["p"][2]),
                   initial_control_z=float(control_before["p"][2]), parked_z=parked_z, control_z=control_z,
                   park_contact_events=park_contacts, contact_errors=contact_errors)
        require(not park_contacts and not contact_errors, "Contact occurred or contact capture failed during the parking interval")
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
        before_peer_reset = (state(candidate), state(control))
        tick = int(world.current_time_step_index)
        peer.apply_saved_pose(update_app=False)
        sim.flush_changes()
        require(int(world.current_time_step_index) == tick and same(before_peer_reset[0], state(candidate))
                and same(before_peer_reset[1], state(control)), "A/A reset advanced physics or changed another actor")
        drive_after = {name: read_drives(obj._articulation_view._physics_view) for name, obj in actors.items()}
        a, b = state(candidate), state(control)
        p = state(peer)
        diagnostic("restored", candidate=serial(a), control=serial(b), peer=serial(p),
                   drive_before={name: {k: v.cpu().tolist() for k, v in drive.items()} for name, drive in drive_before.items()},
                   drive_after={name: {k: v.cpu().tolist() for k, v in drive.items()} for name, drive in drive_after.items()})
        for name, after in drive_after.items():
            require(all(torch.equal(after[k], drive_before[name][k]) for k in after), f"{name} drive reset differs")
        require(np.allclose(a["p"] - b["p"], [-4., 0., 0.], atol=1e-5, rtol=0)
                and np.allclose(a["q"], b["q"], atol=1e-5, rtol=0)
                and np.allclose(a["joint"], b["joint"], atol=1e-5, rtol=0)
                and np.allclose(a["linear"], b["linear"], atol=1e-5, rtol=0)
                and np.allclose(a["angular"], b["angular"], atol=1e-5, rtol=0)
                and np.allclose(a["joint_velocity"], b["joint_velocity"], atol=1e-5, rtol=0),
                "Active saved root or joint state differs from control")
        require(np.allclose(p["p"] - b["p"], [4., 0., 0.], atol=1e-5, rtol=0)
                and all(np.allclose(p[k], b[k], atol=1e-5, rtol=0)
                        for k in ("q", "joint", "linear", "angular", "joint_velocity")),
                "A/A saved root or joint state differs")
        samples = []
        active_contact_offset = len(contact_events)
        for i in range(240):
            world.step(render=False)
            if i in (0, 4, 9, 19, 29, 59, 119, 179, 239):
                a, b, p = state(candidate), state(control), state(peer)
                require(all(np.isfinite(x["p"]).all() for x in (a, b, p)), "Invalid active transform")
                samples.append({"step": i + 1, "candidate_z": float(a["p"][2]),
                                "control_z": float(b["p"][2]),
                                "peer_z": float(p["p"][2]),
                                "max_joint_delta": float(np.max(np.abs(a["joint"] - b["joint"]))),
                                "aa_max_joint_delta": float(np.max(np.abs(p["joint"] - b["joint"]))),
                                "candidate_state": serial(a), "control_state": serial(b), "peer_state": serial(p)})
        active_contacts = contact_events[active_contact_offset:]
        ground_contact_actors = [name for name, obj in actors.items() if any(
            (e["actor0"].startswith(obj.usd_prim_path + "/") and e["actor1"].startswith("/World/defaultGroundPlane/")) or
            (e["actor1"].startswith(obj.usd_prim_path + "/") and e["actor0"].startswith("/World/defaultGroundPlane/"))
            for e in active_contacts)]
        diagnostic("active_samples", samples=samples, contact_events=active_contacts, contact_errors=contact_errors,
                   ground_contact_actors=ground_contact_actors,
                   contact_event_absence_is_not_proof_of_no_contact=True)
        require(not contact_errors and sorted(ground_contact_actors) == sorted(actors), "Ground contact reporting incomplete")
        require(max(abs(v["peer_z"] - v["control_z"]) for v in samples) < 0.02
                and max(v["aa_max_joint_delta"] for v in samples) < 0.05,
                "Independent A/A control motion diverged")
        require(max(abs(v["candidate_z"] - v["control_z"]) for v in samples) < 0.02
                and max(v["max_joint_delta"] for v in samples) < 0.05,
                "Restored active motion diverged from the independent control")
        require(all(-0.1 < samples[-1][key] < 0.5 for key in ("candidate_z", "control_z", "peer_z")),
                "Active actors did not remain on the collision ground")
        result = {"status": "passed", "gpu_dynamics_override": 1, "asset_sha256": args.asset_sha256,
                  "runtime_commit": args.runtime_commit, "runtime_archive_sha256": args.runtime_archive_sha256,
                  "fixture_sha256": args.fixture_sha256,
                  "original_gravity": [False, True], "parked_gravity": [True, True],
                  "restored_gravity": [False, True], "no_physics_tick_on_park_or_activate": True,
                  "peer_state_unchanged_without_tick": True, "native_view_unchanged": True,
                  "drive_commands_restored": True, "parked_z": parked_z, "falling_control_z": control_z,
                  "active_collision_motion_samples": samples, "contact_events": contact_events,
                  "contact_errors": contact_errors, "park_contact_count": len(park_contacts),
                  "ground_contact_actors": ground_contact_actors, "aa_control_included": True}
        # This Isaac build exits the process inside app.close(), so the pending
        # record must be written first. The outer harness verifies the close
        # marker, process status, logs and GPU reaping before accepting it.
        args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        diagnostic("physics_assertions_passed")
        world.stop()
        World.clear_instance()
        app.close(wait_for_replicator=False, skip_cleanup=False)
    except Exception:
        traceback.print_exc()
        sys.stderr.flush()
        sys.stdout.flush()
        # Kit may deadlock during implicit teardown after an exception. Exit the
        # isolated process immediately; the harness still waits for GPU reaping.
        os._exit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asset", type=Path, required=True)
    parser.add_argument("--asset-sha256", required=True)
    parser.add_argument("--fixture-sha256", required=True)
    parser.add_argument("--runtime-commit", required=True)
    parser.add_argument("--runtime-archive-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    main(parser.parse_args())
