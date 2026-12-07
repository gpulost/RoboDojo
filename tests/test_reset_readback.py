from types import SimpleNamespace

import pytest

from robodojo_runtime import shared_world


def test_readback_option_is_explicit_and_direct_only():
    assert shared_world._direct_reset_verification({}) is True
    assert shared_world._direct_reset_verification({"shared_world_reset_mode": "reset_dr_fast",
                                                    "shared_world_verify_reset_state": False}) is False
    for value in (None, 0, 1, "false"):
        with pytest.raises(ValueError, match="must be boolean"):
            shared_world._direct_reset_verification({"shared_world_verify_reset_state": value})
    with pytest.raises(ValueError, match="requires reset_dr_fast"):
        shared_world._direct_reset_verification({"shared_world_verify_reset_state": False})


@pytest.mark.parametrize("verify", [True, False])
@pytest.mark.parametrize("advance", [True, False])
def test_direct_reset_preserves_state_writes_and_task_hooks(monkeypatch, verify, advance):
    events = []
    def event(name):
        return lambda *args, **kwargs: events.append((name, args))
    bindings = SimpleNamespace(reload=event("reload"), verify_saved_poses=event("poses"),
                               snapshot=lambda lane: {"pose": [float(lane)]})
    scene = SimpleNamespace(shared_layouts=bindings, update_env_seeds=event("scene_seeds"))
    manager = SimpleNamespace(update_env_seeds=event("robot_seeds"),
                              control_manager=SimpleNamespace(reset_selected=event("control")),
                              set_origin_endpose=event("origin"), set_robot_init_state=event("init"))
    env = SimpleNamespace(sim=SimpleNamespace(sim=SimpleNamespace(current_time_step_index=17)),
                          num_envs=4, env_seeds=[1, 2, 3, 4], scene_manager=scene,
                          robot_manager=manager, camera_manager=SimpleNamespace(update_env_seeds=event("camera_seeds")),
                          obs_manager=SimpleNamespace(instruction=[None] * 4,
                              desc_manager=SimpleNamespace(instruction=[None] * 4)),
                          traj_recorder=SimpleNamespace(reset_env=event("recorder")),
                          current_env_seed_map={}, success=[False] * 4, end_flag=[True] * 4,
                          take_action_cnt=[1] * 4, _set_env_seeds_full=event("set_seeds"),
                          reset_task_lanes=event("task"))
    world = object.__new__(shared_world.SharedWorld)
    world.env = env
    world._initialized = [True] * 4
    world._direct_peers_checked = False
    monkeypatch.setattr(shared_world, "_direct_lane_state", lambda env, lane, seed: (f"state{lane}", f"text{lane}"))
    monkeypatch.setattr(shared_world, "_restore_state", event("restore"))
    monkeypatch.setattr(shared_world, "_publish_reset_transforms", event("publish"))
    monkeypatch.setattr(shared_world, "_verify_state", event("state"))
    monkeypatch.setattr(shared_world, "_export_state", lambda env, lane: f"peer{lane}")
    if advance:
        def advance_physics(*args):
            events.append(("task", args))
            env.sim.sim.current_time_step_index += 1
        env.reset_task_lanes = advance_physics
    def apply():
        world._apply_reset([1, 3], ["layout1", "layout3"], [11, 33], None,
                           layout_ids=[1, 3], verify_selected=verify)
    if advance:
        with pytest.raises(RuntimeError, match="advanced the resident World's physics clock"):
            apply()
    else:
        apply()
    assert [args[1] for name, args in events if name == "restore"] == [1, 3]
    selected = [1, 3] if verify else []
    peers = [] if advance else [0, 2]
    assert [args[1] for name, args in events if name == "state"] == selected + peers
    assert [args for name, args in events if name == "poses"] == ([([1, 3],)] if verify else [])
    assert [args for name, args in events if name == "task"] == [([1, 3], [1, 3])]
    assert env.take_action_cnt == [1, 0, 1, 0]
    assert env.sim.sim.current_time_step_index == 17 + int(advance)
