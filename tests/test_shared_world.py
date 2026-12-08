import multiprocessing
import random
import sys
import traceback
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from robodojo_runtime import bridge, shared_world


def _stability_world(monkeypatch, *, random_mode):
    world = object.__new__(shared_world.SharedWorld)
    world.env = SimpleNamespace(sim=object(), seed_manager=SimpleNamespace(
        seed_info=list(range(1000)), get_seed_scene_info=lambda i: i),
        scene_manager=SimpleNamespace(validate_shared_rigid_layouts=lambda *args: None))
    world._closed = False
    world._usable = True
    world._initialized = [True] * 4
    world._terminated = [False] * 4
    world._truncated = [False] * 4
    world._last_obs = [None] * 4
    world._layout_rngs = [random.Random(800 + i) for i in range(4)]
    world._fixtures = world._gpu = None
    world.random = random_mode
    world.task_config = {}
    world._apply_reset = lambda lanes, layouts, seeds, states: None
    monkeypatch.setattr(shared_world, '_validate_layouts', lambda layouts, fixtures: None)
    return world


def test_random_unstable_resamples_only_failed_lane_and_commits(monkeypatch):
    world = _stability_world(monkeypatch, random_mode=True)
    before = [r.getstate() for r in world._layout_rngs]
    calls = []
    def prepare(config, layouts, seeds, gpu, *, deadline):
        calls.append((list(layouts), list(seeds), deadline))
        if len(calls) == 1:
            raise shared_world._CandidateUnstable([0], 'UnStableError: lane 0')
        return []
    monkeypatch.setattr(shared_world, '_prepare_candidate', prepare)
    world.reset([3, 1], [7, 5])
    assert len(calls) == 2 and calls[0][2] == calls[1][2]
    assert (calls[0][0][0], calls[0][1][0]) != (calls[1][0][0], calls[1][1][0])
    assert (calls[0][0][1], calls[0][1][1]) == (calls[1][0][1], calls[1][1][1])
    for lane in (0, 2): assert world._layout_rngs[lane].getstate() == before[lane]
    assert all(world._layout_rngs[lane].getstate() != before[lane] for lane in (1, 3))
    for lane, layout, seed in zip((3, 1), calls[1][0], calls[1][1]):
        assert world._episode_metadata[lane] == {"layout_id": layout, "sim_seed": seed}
    assert world._episode_metadata[0] is None


def test_seeded_rng_matches_global_lanes_across_world_partitions():
    config = {"layout_rng_seed": 1234, "layout_rng_lane_offset": 32}
    large = shared_world._layout_rngs(config, 16)
    small = (shared_world._layout_rngs(config, 8) +
             shared_world._layout_rngs({**config, "layout_rng_lane_offset": 40}, 8))
    assert [[r.randrange(1_000_000_000) for _ in range(4)] for r in large] == [
        [r.randrange(1_000_000_000) for _ in range(4)] for r in small]
    assert shared_world._layout_rngs(config, 1)[0].getstate() != shared_world._layout_rngs(
        {**config, "layout_rng_lane_offset": 33}, 1)[0].getstate()
    with pytest.raises(ValueError):
        shared_world._layout_rngs({"layout_rng_seed": -1}, 1)


def test_pickup_reports_native_step_limit():
    world = object.__new__(shared_world.SharedWorld)
    world.task_config = {"task_name": "general_pickup"}
    world.env = SimpleNamespace(num_envs=4, step_lim=200)
    world.env.seed_manager = SimpleNamespace(eval_seed=2)
    info, = world.world_topology()
    assert info["task_name"] == "general_pickup"
    assert info["native_step_limit"] == 200
    assert info["eval_seed"] == 2
    assert info["lanes"] == 4
    assert info["capture_extra_reads"] == 0
    assert info["prestart_candidate"] is False
    assert info["candidate_state_only"] is False
    assert info["pooled_geometry"] == "reference"
    world.task_config["shared_world_candidate_state_only"] = True
    world.task_config["shared_world_capture_extra_reads"] = 7
    info, = world.world_topology()
    assert info["capture_extra_reads"] == 7
    assert info["candidate_state_only"] is True


@pytest.mark.parametrize("mode", [None, "render", "zero_delay"])
def test_topology_reports_capture_mode(mode):
    world = object.__new__(shared_world.SharedWorld)
    world.task_config = {"task_name": "general_pickup"}
    world.env = SimpleNamespace(num_envs=1, step_lim=200)
    if mode is not None:
        world.task_config["shared_world_capture_mode"] = mode
    if mode == "zero_delay":
        world._zero_delay_settings = {"hydra_wait_idle": True, "hydra_render_complete_order": 1000}
    topology, = world.world_topology()
    assert topology["capture_mode"] == (mode or "render")
    if mode == "zero_delay":
        assert topology["hydra_wait_idle"] is True
        assert topology["hydra_render_complete_order"] == 1000
    else:
        assert "hydra_wait_idle" not in topology


def test_topology_reports_actual_physx_override_without_keep_awake():
    world = object.__new__(shared_world.SharedWorld)
    world.task_config = {"task_name": "general_pickup"}
    calls = []
    physics = SimpleNamespace(get_overwrite_gpu_setting=lambda: calls.append(True) or 1)
    world.env = SimpleNamespace(num_envs=1, step_lim=200, sim=None, physics_interface=physics)
    assert "physx_dynamics_override" not in world.world_topology()[0]
    assert calls == []
    world.env.sim = object()
    assert world.world_topology()[0]["physx_dynamics_override"] == 1
    assert calls == [True]
    world.env.physics_interface = object()
    assert "physx_dynamics_override" not in world.world_topology()[0]


def test_native_instance_is_explicit_and_pickup_only():
    pickup = {"task_name": "general_pickup"}
    assert shared_world._pooled_geometry(pickup) == "reference"
    native = {**pickup, "shared_world_pooled_geometry": "native_instance"}
    assert shared_world._pooled_geometry(native) == "native_instance"
    with pytest.raises(ValueError):
        shared_world._pooled_geometry({**pickup, "shared_world_pooled_geometry": "inactive_visual"})
    with pytest.raises(ValueError):
        shared_world._pooled_geometry({"task_name": "put_bottles_into_dustbin",
                                       "shared_world_pooled_geometry": "native_instance"})
    with pytest.raises(ValueError):
        shared_world._pooled_geometry({**pickup, "shared_world_pool_audit": True})
    with pytest.raises(ValueError):
        shared_world._pooled_geometry({**native, "shared_world_pool_audit": "true"})
    world = object.__new__(shared_world.SharedWorld)
    world.task_config = native
    world.env = SimpleNamespace(num_envs=16, step_lim=200)
    info, = world.world_topology()
    assert info["lanes"] == 16 and info["pooled_geometry"] == "native_instance"


def test_opt_in_pool_audit_only_after_initial_reset_and_cached(monkeypatch):
    from robodojo_runtime import pool_audit
    world = object.__new__(shared_world.SharedWorld)
    world.task_config = {"task_name": "general_pickup", "shared_world_pooled_geometry": "native_instance",
                         "shared_world_pool_audit": True}
    world.env = SimpleNamespace(num_envs=2, step_lim=200)
    world._initialized = [False, False]
    world._cold_pool_audit = None
    calls = []
    monkeypatch.setattr(pool_audit, "read_native_pool", lambda w: calls.append(w) or {"per_lane": [0, 1]})
    assert "pool_audit" not in world.world_topology()[0]
    world._initialized[:] = [True, True]
    assert world.world_topology()[0]["pool_audit"] == {"per_lane": [0, 1]}
    assert world.world_topology()[0]["pool_audit"] == {"per_lane": [0, 1]}
    assert calls == [world]


@pytest.mark.parametrize("attached", [0, 9223001])
def test_pool_audit_timeline_can_have_no_explicit_attachment(attached):
    from robodojo_runtime.pool_audit import _validate_stage_ids
    _validate_stage_ids(9223001, 9223001, attached, True, True)


@pytest.mark.parametrize("args", [
    (0, 0, 0, True, True), (9223001, 9223002, 0, True, True),
    (9223001, 9223001, 9223002, True, True), (9223001, 9223001, 0, False, True),
    (9223001, 9223001, 0, True, False),
])
def test_pool_audit_rejects_foreign_stage(args):
    from robodojo_runtime.pool_audit import _validate_stage_ids
    with pytest.raises(RuntimeError, match="stage mismatch"):
        _validate_stage_ids(*args)


def test_direct_pickup_accepts_first_draw_without_candidate(monkeypatch):
    world = _stability_world(monkeypatch, random_mode=True)
    world.task_config.update(task_name="general_pickup", shared_world_reset_mode="reset_dr_fast")
    world._catalog = SimpleNamespace(validate=lambda layout: None)
    monkeypatch.setattr(shared_world, "_prepare_candidate", lambda *a, **k: pytest.fail("candidate invoked"))
    world.env.num_envs = 4
    world.env.step_lim = 200
    expected = random.Random()
    expected.setstate(world._layout_rngs[2].getstate())
    layout, seed = expected.randrange(1000), expected.randrange(1_000_000_000)
    calls = []
    world._apply_reset = lambda *args, layout_ids: calls.append((*args, layout_ids))
    world.reset([2], [77])
    assert calls == [([2], [layout], [seed], None, [layout])]
    assert world._episode_metadata == [None, None, {"layout_id": layout, "sim_seed": seed}, None]
    world.env.sim = SimpleNamespace(sim=SimpleNamespace(current_time_step_index=7))
    world.env.take_action_cnt = [4, 8, 0, 0]
    info, = world.world_topology()
    assert info["physics_tick"] == 7
    assert info["lane_action_counts"] == [4, 8, 0, 0]
    assert info["lane_episodes"][2] == {"layout_id": layout, "sim_seed": seed}
    assert info["reset_mode"] == "reset_dr_fast"
    assert info["candidate_processes"] == 0


def test_direct_lane_state_uses_layout_and_robot_defaults_without_peer_changes(monkeypatch):
    values = np.array
    obj = SimpleNamespace(default_pos=[1., 2., 3.], default_ori=[0., 0., 0., 1.],
                          _default_linear_velocity=[0., 0., 0.], _default_angular_velocity=[0., 0., 0.])
    monkeypatch.setattr(shared_world, "_active_rigid_bodies", lambda scene, lane: {"target": obj})
    default_root = np.zeros((2, 13), dtype=np.float32)
    default_root[:, 3] = 1
    data = SimpleNamespace(default_root_state=default_root, default_joint_pos=values([[2.], [3.]]),
                           default_joint_vel=values([[0.], [0.]]))
    calls = []
    camera = SimpleNamespace(get_local_pose=lambda: ([0., 1., 2.], [1., 0., 0., 0.]))
    def sample(lane, seed):
        assert (lane, seed) == (1, 2345)
        return "instruction for lane one"
    env = SimpleNamespace(scene_manager=object(), robot_manager=SimpleNamespace(robot_key=[SimpleNamespace(data=data)]),
                          camera_manager=SimpleNamespace(cameras_xform=[[], [camera]],
                              init_camera_pose=lambda *, env_ids, local_rng: calls.append(env_ids)),
                          obs_manager=SimpleNamespace(sample_lane_instruction=sample))
    rng_before = np.random.get_state()
    (bodies, robots, cameras), instruction = shared_world._direct_lane_state(env, 1, 2345)
    assert calls == [[1]]
    np.testing.assert_array_equal(bodies["target"][0], obj.default_pos)
    np.testing.assert_array_equal(robots[0][1], data.default_joint_pos[1])
    np.testing.assert_array_equal(robots[0][5], [0.])
    np.testing.assert_array_equal(cameras[0][0], [0., 1., 2.])
    assert instruction == "instruction for lane one"
    assert np.array_equal(np.random.get_state()[1], rng_before[1])
    assert np.random.get_state()[2:] == rng_before[2:]


def test_unlabelled_pickup_bodies_have_stable_noncolliding_keys():
    rigid = SimpleNamespace(model_name="toy")
    clutter = SimpleNamespace(model_name="toy")
    records = [{"category_idx": 2, "inst_name": "a", "label": "target"},
               {"category_idx": 2, "inst_name": "b", "type": "cluttered"}]
    scene = SimpleNamespace(layout_manager=SimpleNamespace(get_layout_records=lambda *_: records),
                            _rigid_and_dynamic_objects=[{"a": rigid, "b": clutter}])
    assert shared_world._active_rigid_bodies(scene, 0) == {
        ("target", 2): rigid, (None, "Clutter", "toy", 2): clutter}


def test_random_unstable_exhaustion_is_bounded_and_rolls_back(monkeypatch):
    world = _stability_world(monkeypatch, random_mode=True)
    before = [r.getstate() for r in world._layout_rngs]
    calls = []
    def prepare(config, layouts, seeds, gpu, *, deadline):
        calls.append((list(layouts), list(seeds), deadline))
        raise shared_world._CandidateUnstable([1], 'UnStableError: lane 1')
    monkeypatch.setattr(shared_world, '_prepare_candidate', prepare)
    with pytest.raises(shared_world.RandomSceneUnstableExhausted, match='remains unstable') as exc:
        world.reset([3, 1], [7, 5])
    assert len(calls) == 8 and len({c[2] for c in calls}) == 1
    assert len({(c[0][0], c[1][0]) for c in calls}) == 1
    assert len({(c[0][1], c[1][1]) for c in calls}) == 8
    assert 'UnStableError' not in str(exc.value)
    assert world._usable and [r.getstate() for r in world._layout_rngs] == before


def test_random_unstable_with_camera_retry_has_one_shared_bound(monkeypatch):
    world = _stability_world(monkeypatch, random_mode=True)
    calls = []
    def once(config, layouts, seeds, gpu, deadline):
        calls.append((list(layouts), list(seeds), deadline))
        if len(calls) % 2:
            return 'camera_timeout', 'camera was not ready'
        return 'unstable', {'lanes': (0,), 'detail': 'UnStableError: unstable'}
    monkeypatch.setattr(shared_world, '_prepare_candidate_once', once)
    before = [r.getstate() for r in world._layout_rngs]
    with pytest.raises(shared_world.RandomSceneUnstableExhausted) as exc:
        world.reset([3, 1], [7, 5])
    assert len(calls) == 16 and len({c[2] for c in calls}) == 1
    for i in range(0, 16, 2): assert calls[i] == calls[i + 1]
    assert 'UnStableError' not in ''.join(traceback.format_exception(exc.value))
    assert [r.getstate() for r in world._layout_rngs] == before


def test_fixed_unstable_does_not_resample(monkeypatch):
    world = _stability_world(monkeypatch, random_mode=False)
    calls=[]
    def prepare(config, layouts, seeds, gpu):
        calls.append((layouts, seeds))
        raise shared_world._CandidateUnstable([0], 'UnStableError: fixed layout')
    monkeypatch.setattr(shared_world, '_prepare_candidate', prepare)
    with pytest.raises(shared_world._CandidateUnstable, match='UnStableError'):
        world.reset([3, 1], [7, 5])
    assert calls == [([7, 5], [7, 5])]


def test_all_unstable_vendor_exception_uses_recorded_lane_flags(monkeypatch):
    class VendorUnstable(Exception): pass
    monkeypatch.setitem(sys.modules, 'utils', SimpleNamespace())
    monkeypatch.setitem(sys.modules, 'utils.cluttered_generator', SimpleNamespace(UnStableError=VendorUnstable))
    env = SimpleNamespace(success=[False, False])
    def fail(*args, **kwargs):
        raise VendorUnstable('all unstable')
    monkeypatch.setattr(shared_world, '_reset_layouts', fail)
    with pytest.raises(shared_world._CandidateUnstable) as exc:
        shared_world._reset_validated(env, [1, 2], [3, 4])
    assert exc.value.lanes == (0, 1)
    env.success = [True, True]
    with pytest.raises(VendorUnstable):
        shared_world._reset_validated(env, [1, 2], [3, 4])


def test_camera_retry_respects_one_shared_candidate_deadline(monkeypatch):
    ticks = iter([100.0, 100.0, 111.0])
    monkeypatch.setattr(shared_world, "time", SimpleNamespace(monotonic=lambda: next(ticks)))
    calls = []
    def once(config, layouts, seeds, gpu, deadline):
        calls.append((layouts, seeds, deadline))
        return "camera_timeout", "test"
    monkeypatch.setattr(shared_world, "_prepare_candidate_once", once)
    layouts, seeds = ["layout"], [42]
    with pytest.raises(TimeoutError, match="Timed out preparing"):
        shared_world._prepare_candidate({"shared_world_timeouts": {"candidate": 10}}, layouts, seeds, None)
    assert calls == [(layouts, seeds, 110.0)]


def test_shared_vector_routes_global_seeds_and_dictionary_actions(monkeypatch):
    events = []

    class Scene:
        def __init__(self, config, *, n_envs):
            self.closed = False
            events.append(("construct", config["shared_world"], n_envs))

        def call(self, method, *args):
            return getattr(self, method)(*args)

        def reset(self, lanes, seeds):
            events.append(("reset", lanes, seeds))

        def get_obs(self):
            return list(range(4))

        def step(self, actions):
            events.append(("step", actions.shape))
            return [(lane, lane, lane == 3, False, {}) for lane in range(4)]

        def check_seeds(self, seeds):
            return [seed < 2 for seed in seeds]

        def close(self, clear_cache):
            if not self.closed:
                self.closed = True
                events.append(("close", clear_cache))

    monkeypatch.setattr(bridge, "_RemoteEnv", Scene)
    env = bridge.VectorEnv({"shared_world": True}, 4, [0, 1, 2, 3])
    env.reset([3, 1], [5, 6, 7, 8])
    parts = {key: np.zeros((4, 2, width)) for key, width in zip(bridge.JOINT_KEYS, env.action_dims)}
    obs, reward, term, trunc, info = env.step(parts)
    assert env.get_obs() == obs == [0, 1, 2, 3]
    assert reward.tolist() == [0, 1, 2, 3] and reward.dtype == np.float32
    assert term.tolist() == [False, False, False, True] and not trunc.any()
    assert info == [{}, {}, {}, {}]
    assert env.check_seeds([0, 3]) == [True, False]
    assert env.env_seeds == [0, 6, 2, 8]
    env.close(False)
    env.close()
    assert events == [("construct", True, 4), ("reset", [3, 1], [8, 6]), ("step", (4, 2, 14)), ("close", False)]


@pytest.mark.parametrize("mode", [None, False, [], "atlas"])
def test_vector_rejects_unknown_shared_world_camera_mode(mode):
    with pytest.raises(ValueError, match="shared_world_camera_mode"):
        bridge.VectorEnv({"shared_world": True, "shared_world_camera_mode": mode}, 1, [0])


def test_per_camera_mode_requires_shared_world():
    with pytest.raises(ValueError, match="requires shared_world=True"):
        bridge.VectorEnv({"shared_world_camera_mode": "per_camera"}, 1, [0])


def test_vector_rejects_per_camera_until_warm_reset_is_validated():
    with pytest.raises(RuntimeError, match="per_camera is disabled"):
        bridge.VectorEnv({"shared_world": True, "shared_world_camera_mode": "per_camera"}, 1, [0])


@pytest.mark.parametrize("state_only", [False, True])
def test_per_camera_products_belong_to_the_live_world_only(monkeypatch, state_only):
    config = {
        "task_name": "put_bottles_into_dustbin",
        "shared_world": True,
        "shared_world_camera_mode": "per_camera",
    }
    if state_only:
        config["shared_world_candidate_state_only"] = True
    calls = []

    def native_init(self, config, *, n_envs, fast_shutdown, per_camera_render_products=False,
                    gpu=None, state_only_candidate=False):
        calls.append((n_envs, fast_shutdown, per_camera_render_products, state_only_candidate))
        self.env = SimpleNamespace(obs_manager=SimpleNamespace(instruction=["reset"] * n_envs))

    monkeypatch.setattr(bridge.NativeEnv, "__init__", native_init)
    monkeypatch.setattr(bridge.NativeEnv, "close", lambda *args: calls.append("close"))
    monkeypatch.setattr(shared_world, "_reset_validated", lambda *args: None)
    monkeypatch.setattr(shared_world, "_export_state", lambda env, lane: lane)
    connection = SimpleNamespace(send=calls.append, close=lambda: calls.append("disconnect"))
    shared_world.SharedWorld(config, 4, fast_shutdown=True)
    shared_world._candidate_worker(connection, config, ["layout3", "layout1"], [18, 10], None)
    assert calls == [
        (4, True, True, False),
        (2, True, False, state_only),
        ("ok", [(0, "reset"), (1, "reset")]),
        "disconnect",
        "close",
    ]


@pytest.mark.parametrize("n_envs", [4])
def test_worker_replies_before_kit_shutdown(monkeypatch, n_envs):
    closing = threading.Event()
    release = threading.Event()

    class Scene:
        def __init__(self, config, count=None, *, fast_shutdown=False):
            assert count == n_envs and fast_shutdown == (n_envs is not None)

        def close(self, clear_cache):
            assert clear_cache
            closing.set()
            release.wait(5)

    monkeypatch.setattr(shared_world, "SharedWorld", Scene)
    monkeypatch.setattr(bridge, "NativeEnv", Scene)
    owner, worker = multiprocessing.Pipe()
    thread = threading.Thread(target=bridge._worker, args=(worker, {}, n_envs))
    thread.start()
    try:
        assert owner.poll(5) and owner.recv() == (True, None)
        owner.send(("close", (True,)))
        assert owner.poll(5) and owner.recv() == (True, None)
        assert closing.wait(5)
    finally:
        release.set()
        owner.close()
        thread.join(5)
    assert not thread.is_alive()


@pytest.mark.parametrize("use_fabric", [False, True])
def test_reset_publishes_current_transforms_without_stepping(use_fabric, monkeypatch):
    events = []
    sim = SimpleNamespace(
        forward=lambda: events.append("fabric"),
        physics_sim_view=SimpleNamespace(update_articulations_kinematic=lambda: events.append("kinematics")),
    )
    env = SimpleNamespace(
        use_fabric=use_fabric,
        sim=SimpleNamespace(sim=sim),
        physics_interface=SimpleNamespace(update_transformations=lambda *args: events.append(("usd", args))),
    )
    monkeypatch.setattr(shared_world, "_publish_selected_rigid_to_usd",
                        lambda env, lanes: events.append(("rigid", lanes)))
    shared_world._publish_reset_transforms(env, [3, 1])
    assert events == (["fabric"] if use_fabric else ["kinematics", ("usd", (False, True)), ("rigid", [3, 1])])


def test_shared_frames_latch_independent_rewards_done_and_terminal_observation(monkeypatch):
    batches = []

    def apply_targets(controls, lanes):
        batches.append((lanes, controls))

    def get_reward(final_check, *, env_idx_list):
        assert final_check
        reward_reads.append(list(env_idx_list))
        return [float(scene.env.take_action_cnt[0] == 1 and 0 in env_idx_list), 0.0, 0.0]

    def capture(lanes):
        for lane in lanes:
            scene._last_obs[lane] = (lane, len(batches))

    reward_reads = []
    scene = object.__new__(shared_world.SharedWorld)
    scene.env = SimpleNamespace(
        num_envs=3, step_lim=4, take_action_cnt=[0, 1, 0], end_flag=[False] * 3,
        apply_targets=apply_targets, reward_manager=SimpleNamespace(get_reward=get_reward),
    )
    scene.task_config = {"max_episode_steps": 3}
    scene.action_dims = (6, 6, 1, 1)
    scene._terminated = [False] * 3
    scene._truncated = [False] * 3
    scene._last_obs = [None] * 3
    scene._closed = False
    scene._usable = True
    scene._initialized = [True] * 3
    monkeypatch.setattr(scene, "_capture", capture)
    monkeypatch.setattr(shared_world, "_control_info_from_action", lambda env, target, mode: target)
    actions = np.zeros((3, 4, 14))
    actions[:, :, 0] = np.arange(3)[:, None]
    obs, rewards, terminated, truncated, infos = zip(*scene.step(actions))
    assert obs == ((0, 1), (1, 2), (2, 3))
    assert rewards == (1.0, 0.0, 0.0)
    assert terminated == (True, False, False)
    assert truncated == (False, True, True)
    assert [info["executed_steps"] for info in infos] == [1, 2, 3]
    assert reward_reads == [[0, 1, 2], [0, 1, 2], [1, 2], [1, 2], [2], [2]]
    assert [(lanes, [control["left_arm_joint_state"][0] for control in controls])
            for lanes, controls in batches] == [([0, 1, 2], [0, 1, 2]), ([1, 2], [1, 2]), ([2], [2])]
    assert [info["executed_steps"] for *_, info in scene.step(actions)] == [0, 0, 0]


def test_step_error_closes_chunk_to_retry(monkeypatch):
    scene = object.__new__(shared_world.SharedWorld)
    scene._closed = False
    scene._usable = True
    scene._initialized = [True]

    def fail(actions):
        raise RuntimeError("terminal frame failed after physics")

    monkeypatch.setattr(scene, "_step", fail)
    with pytest.raises(RuntimeError, match="terminal frame failed"):
        scene.step(None)
    with pytest.raises(RuntimeError, match="needs to be recreated"):
        scene.get_obs()


def test_reset_readback_accepts_equivalent_quaternion_sign(monkeypatch):
    identity = np.array([1.0, 0.0, 0.0, 0.0])
    zero = np.zeros(3)
    body = ("bottle0", 41)
    incoming = ({body: (zero, identity, zero, zero)}, [], [(zero, identity)])
    current = ({body: (zero, -identity, zero, zero)}, [], [(zero, -identity)])
    monkeypatch.setattr(shared_world, "_export_state", lambda env, lane: current)
    shared_world._verify_state(None, 3, incoming)


@pytest.mark.parametrize("corruption", [None, "position", "velocity", "drive_target"])
def test_reset_readback_uses_physx_state_for_selected_lane(corruption):
    lane = 3
    origins = np.array([[0, 0, 0], [0, 4, 0], [4, 0, 0], [4, 4, 0]])
    position = np.array([0.2, -0.3, 0.4])
    rotation = np.array([4, 1, 2, 3]) / np.sqrt(30)
    velocity = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
    root = np.concatenate((position, rotation, velocity))
    cached_root = np.zeros((4, 13))
    cached_root[lane] = root
    cached_root[lane, :3] += origins[lane]
    raw_pose = np.zeros((4, 7))
    raw_pose[lane] = np.concatenate((position + origins[lane], -rotation[[1, 2, 3, 0]]))
    raw_velocity = np.zeros((4, 6))
    raw_velocity[lane] = velocity
    if corruption == "position":
        raw_pose[lane, 0] += 0.5
    elif corruption == "velocity":
        raw_velocity[lane, 5] += 0.5

    joint_buffer = np.arange(8, dtype=float).reshape(4, 2)
    raw_target = joint_buffer + 2
    if corruption == "drive_target":
        raw_target[lane, 1] += 0.5
    actor = SimpleNamespace(
        data=SimpleNamespace(
            root_state_w=cached_root,
            joint_pos_target=joint_buffer + 2,
            joint_vel_target=joint_buffer + 3,
            joint_effort_target=joint_buffer + 4,
        ),
        root_physx_view=SimpleNamespace(
            get_root_transforms=lambda: raw_pose,
            get_root_velocities=lambda: raw_velocity,
            get_dof_positions=lambda: joint_buffer,
            get_dof_velocities=lambda: joint_buffer + 1,
            get_dof_position_targets=lambda: raw_target,
            get_dof_velocity_targets=lambda: joint_buffer + 3,
            get_dof_actuation_forces=lambda: joint_buffer + 4,
        ),
    )
    env = SimpleNamespace(
        env_origins=origins,
        scene_manager=SimpleNamespace(
            layout_manager=SimpleNamespace(get_layout_records=lambda lane, kind: []),
        ),
        robot_manager=SimpleNamespace(robot_key=[actor]),
        camera_manager=SimpleNamespace(cameras_xform=[[], [], [], []]),
    )
    expected = ({}, [(root, *(joint_buffer[lane] + i for i in range(5)))], [])

    if corruption is None:
        _, robots, _ = shared_world._export_state(env, lane)
        np.testing.assert_allclose(robots[0][0], np.concatenate((position, -rotation, velocity)))
        shared_world._verify_state(env, lane, expected)
    else:
        component = 3 if corruption == "drive_target" else 0
        with pytest.raises(RuntimeError, match=f"Shared lane 3 diverged.*robot 0 component {component}"):
            shared_world._verify_state(env, lane, expected)


def test_restore_writes_selected_drive_commands_without_flushing_peers():
    import torch

    initial = torch.arange(8, dtype=torch.float32).reshape(4, 2)
    pos_target = initial.clone()
    vel_target = initial.clone() + 10
    effort_target = initial.clone() + 20
    backend = tuple(value.clone() - 30 for value in (pos_target, vel_target, effort_target))

    def write_to(buffer):
        def write(values, env_ids):
            buffer[env_ids] = values

        return write

    def write_backend(buffer):
        def write(values, indices):
            assert values.shape == buffer.shape
            buffer[indices] = values[indices]

        return write

    def ignore(*args, **kwargs):
        pass

    actor = SimpleNamespace(
        device="cpu",
        data=SimpleNamespace(
            joint_pos_target=pos_target,
            joint_vel_target=vel_target,
            joint_effort_target=effort_target,
        ),
        root_physx_view=SimpleNamespace(
            set_dof_position_targets=write_backend(backend[0]),
            set_dof_velocity_targets=write_backend(backend[1]),
            set_dof_actuation_forces=write_backend(backend[2]),
        ),
        reset=ignore,
        write_root_state_to_sim=ignore,
        write_joint_state_to_sim=ignore,
        set_joint_position_target=write_to(pos_target),
        set_joint_velocity_target=write_to(vel_target),
        set_joint_effort_target=write_to(effort_target),
    )
    env = SimpleNamespace(
        env_origins=torch.zeros(4, 3),
        scene_manager=SimpleNamespace(
            layout_manager=SimpleNamespace(get_layout_records=lambda lane, kind: []),
        ),
        robot_manager=SimpleNamespace(robot_key=[actor]),
        camera_manager=SimpleNamespace(cameras_xform=[[] for _ in range(4)]),
    )
    peer_original = tuple(value[[0, 2]].clone() for value in backend)
    for lane in (3, 1):
        targets = tuple(torch.full((2,), 30.0 + lane + offset) for offset in range(3))
        robot = (torch.zeros(13), torch.zeros(2), torch.zeros(2), *targets)
        shared_world._restore_state(env, lane, ({}, [robot], []))
        for raw, values in zip(backend, targets, strict=True):
            torch.testing.assert_close(raw[lane], values)
    for raw, values in zip(backend, peer_original, strict=True):
        torch.testing.assert_close(raw[[0, 2]], values)


@pytest.mark.parametrize("rejection", ["layout", "candidate"])
def test_reset_preflight_failure_keeps_episode_bookkeeping(monkeypatch, rejection):
    calls = []

    def validate(lanes, layouts):
        assert lanes == [3, 1]
        assert layouts == [7, 5]
        calls.append("layout")
        if rejection == "layout":
            raise ValueError("unsupported bottle scale")

    def prepare(config, layouts, seeds, gpu):
        assert layouts == seeds == [7, 5]
        assert gpu is scene._gpu
        calls.append("candidate")
        raise RuntimeError("UnStableError")

    scene = object.__new__(shared_world.SharedWorld)
    scene.env = SimpleNamespace(
        num_envs=4, sim=object(), seed_manager=SimpleNamespace(get_seed_scene_info=lambda seed: seed),
        scene_manager=SimpleNamespace(validate_shared_rigid_layouts=validate),
    )
    scene._closed = False
    scene._usable = True
    scene._initialized = [True] * 4
    scene._truncated = [True, False, False, True]
    scene._last_obs = [0, 1, 2, 3]
    scene.random = False
    scene.task_config = {}
    scene._gpu = object()
    scene._fixtures = None
    monkeypatch.setattr(shared_world, "_validate_layouts", lambda layouts, fixtures: None)
    monkeypatch.setattr(shared_world, "_prepare_candidate", prepare)
    if rejection == "layout":
        with pytest.raises(ValueError, match="unsupported bottle scale"):
            scene.reset([3, 1], [7, 5])
        assert calls == ["layout"]
    else:
        with pytest.raises(RuntimeError, match="UnStableError"):
            scene.reset([3, 1], [7, 5])
        assert calls == ["layout", "candidate"]
    assert scene._usable
    assert scene._truncated == [True, False, False, True]
    assert scene._last_obs == [0, 1, 2, 3]


@pytest.fixture
def cold_world(monkeypatch):
    monkeypatch.setattr(shared_world, "_prepare_shared_catalog", lambda *args: {})
    monkeypatch.syspath_prepend(str(bridge.source_root()))

    def noop(*args):
        pass

    class Task:
        def reset(self, *, seed):
            assert seed == [0, 3]
            self.sim = object()
            self.fixture_poses = ["offscreen", "offscreen"]

    class Collect(Task):
        pass

    def layout(seed):
        models = {0: (0, 2, 22, 25), 3: (5, 22, 25, 41)}[seed]
        return {
            "Rigid": {"bottle": [
                {"label": f"bottle{i}", "category_idx": model} for i, model in enumerate(models)
            ]},
            "Geometry": {}, "Room": {}, "Table": {"static": True}, "Ground": {}, "Background": {},
        }

    world = object.__new__(shared_world.SharedWorld)
    world.env = env = Collect()
    env.num_envs = 2
    env.sim = None
    env.seed_manager = SimpleNamespace(get_seed_scene_info=layout)
    env.traj_recorder = SimpleNamespace(reset_all=noop)
    env.scene_manager = SimpleNamespace(
        layout_manager=SimpleNamespace(set_saved_layout=noop), validate_shared_rigid_layouts=noop,
    )
    env.obs_manager = SimpleNamespace(reset=noop)
    env.robot_manager = SimpleNamespace(set_origin_endpose=noop, set_robot_init_state=noop)
    env.reward_manager = SimpleNamespace(init_state=noop)
    env.run_reward = noop
    world.random = False
    world.task_config = {}
    world._gpu = None
    world._fixtures = None
    world._closed = False
    world._usable = True
    world._initialized = [False, False]
    world._terminated = [False, False]
    world._truncated = [False, False]
    world._last_obs = [None, None]
    return world


def test_cold_reset_apply_failure_requires_recreation(cold_world, monkeypatch):
    monkeypatch.setattr(shared_world, "_prepare_candidate", lambda *args: [])

    def fail(*args):
        raise RuntimeError("failed while applying candidate")

    monkeypatch.setattr(cold_world, "_apply_reset", fail)
    with pytest.raises(RuntimeError, match="failed while applying candidate"):
        cold_world.reset([1, 0], [3, 0])
    assert cold_world._initialized == [False, False]
    with pytest.raises(RuntimeError, match="needs to be recreated"):
        cold_world.reset([1, 0], [3, 0])


def test_cold_candidate_failure_allows_retry(cold_world, monkeypatch):
    def fail(*args):
        raise RuntimeError("candidate unstable")

    monkeypatch.setattr(shared_world, "_prepare_candidate", fail)
    with pytest.raises(RuntimeError, match="candidate unstable"):
        cold_world.reset([1, 0], [3, 0])
    assert cold_world._initialized == [False, False]
    assert cold_world._fixtures is None
    monkeypatch.setattr(shared_world, "_prepare_candidate", lambda *args: [])
    monkeypatch.setattr(cold_world, "_apply_reset", lambda *args: None)
    cold_world.reset([1, 0], [3, 0])
    assert cold_world._initialized == [True, True]


def test_camera_retry_only_renders_without_advancing_physics(monkeypatch):
    import sys

    class CameraNotReady(RuntimeError):
        pass

    monkeypatch.setitem(sys.modules, "env.camera_manager.capture.camera_view",
                        SimpleNamespace(CameraNotReady=CameraNotReady))
    monkeypatch.setattr(shared_world, "_training_observation", lambda raw, instruction: raw)
    sim = SimpleNamespace(physics_tick=37, renders=0)

    def render():
        sim.renders += 1

    def get_obs(*, env_idx_list):
        assert sim.physics_tick == 37
        if sim.renders < 3:
            raise CameraNotReady("camera A rgb empty")
        return [{"instruction": "task"}]

    world = object.__new__(shared_world.SharedWorld)
    world.env = SimpleNamespace(render=render, obs_manager=SimpleNamespace(get_obs=get_obs))
    world._last_obs = [None]
    world._capture([0])
    assert sim.physics_tick == 37
    assert sim.renders == 3
    assert world._last_obs == [{"instruction": "task"}]


def test_camera_retry_stops_at_deadline(monkeypatch):
    import sys

    class CameraNotReady(RuntimeError):
        pass

    monkeypatch.setitem(sys.modules, "env.camera_manager.capture.camera_view",
                        SimpleNamespace(CameraNotReady=CameraNotReady))
    clock = iter([0.0, 0.0, 31.0, 31.0])
    monkeypatch.setattr(shared_world.time, "monotonic", lambda: next(clock))
    def not_ready(**kwargs):
        raise CameraNotReady("camera A rgb empty")
    world = object.__new__(shared_world.SharedWorld)
    world.env = SimpleNamespace(render=lambda: None, obs_manager=SimpleNamespace(get_obs=not_ready))
    with pytest.raises(RuntimeError, match="not ready after 1 renders.*camera A rgb empty"):
        world._capture([0])


def test_configured_camera_retries_after_slow_first_render(monkeypatch, caplog):
    import sys
    class NotReady(RuntimeError): pass
    monkeypatch.setitem(sys.modules, "env.camera_manager.capture.camera_view",
                        SimpleNamespace(CameraNotReady=NotReady))
    monkeypatch.setattr(shared_world, "_training_observation", lambda raw, instruction: raw)
    clock = SimpleNamespace(now=0.0, renders=0)
    monkeypatch.setattr(shared_world.time, "monotonic", lambda: clock.now)
    def render():
        clock.renders += 1
        clock.now += 40 if clock.renders == 1 else 1
    def read(**kwargs):
        if clock.renders == 1: raise NotReady("empty")
        return [{"instruction": "task"}]
    world = object.__new__(shared_world.SharedWorld)
    world.task_config = {"shared_world_camera_timeout_s": 180}
    world.env = SimpleNamespace(render=render, obs_manager=SimpleNamespace(get_obs=read))
    world._last_obs = [None]
    world._capture([0])
    assert clock.renders == 2 and clock.now == 41
    assert "attempt=1 elapsed_s=40.000 budget_s=180.000" in caplog.text
    assert "camera ready" in caplog.text


def test_camera_retry_stops_at_rpc_deadline_even_with_large_frame_budget(monkeypatch, caplog):
    import sys
    class NotReady(RuntimeError): pass
    monkeypatch.setitem(sys.modules, "env.camera_manager.capture.camera_view",
                        SimpleNamespace(CameraNotReady=NotReady))
    clock = SimpleNamespace(now=0.0, renders=0)
    monkeypatch.setattr(shared_world.time, "monotonic", lambda: clock.now)
    def render():
        clock.renders += 1
        clock.now += 10
    def read(**kwargs): raise NotReady("empty")
    world = object.__new__(shared_world.SharedWorld)
    world.task_config = {"shared_world_camera_timeout_s": 180}
    world._rpc_deadline = 31.0
    world.env = SimpleNamespace(render=render, obs_manager=SimpleNamespace(get_obs=read))
    world._last_obs = [None]
    with pytest.raises(RuntimeError, match="not ready after 3 renders"):
        world._capture([0])
    assert clock.renders == 3 and clock.now == 30
    assert "budget_s=30.000 rpc_limited=True" in caplog.text


def test_camera_retry_has_finite_attempt_limit(monkeypatch):
    import sys
    class NotReady(RuntimeError): pass
    monkeypatch.setitem(sys.modules, "env.camera_manager.capture.camera_view",
                        SimpleNamespace(CameraNotReady=NotReady))
    world = object.__new__(shared_world.SharedWorld)
    world.task_config = {"shared_world_camera_timeout_s": 180}
    calls = []
    def read(**kwargs):
        calls.append(1)
        raise NotReady("empty")
    world.env = SimpleNamespace(render=lambda: None, obs_manager=SimpleNamespace(get_obs=read))
    world._last_obs = [None]
    with pytest.raises(RuntimeError, match="not ready after 20 renders"):
        world._capture([0])
    assert len(calls) == 20


def test_worker_applies_rpc_deadline_only_during_request(monkeypatch):
    events = []
    class FakeWorld:
        def __init__(self, config, n_envs, fast_shutdown):
            self._rpc_deadline = None
        def probe(self):
            events.append(self._rpc_deadline)
            return 'done'
        def close(self, clear_cache):
            events.append(self._rpc_deadline)
    monkeypatch.setattr(shared_world, 'SharedWorld', FakeWorld)
    class Channel:
        def __init__(self): self.messages = iter([('probe', (), 1234.0), ('close', (False,), 1300.0)])
        def send(self, value): events.append(value)
        def recv(self): return next(self.messages)
        def close(self): pass
    bridge._worker(Channel(), {}, n_envs=1)
    assert events == [(True, None), 1234.0, (True, 'done'), (True, None), None]



def test_swh_barrier_requires_each_selected_product_from_post_change_update():
    barrier = shared_world._CameraFrameBarrier(["left", "right"])
    barrier.rendered("left", 40)
    barrier.rendered("right", 40)
    assert not barrier.ready()
    barrier.pre_update(41)
    barrier.pre_update(42)
    barrier.rendered("left", 41)
    barrier.rendered("unrelated", 100)
    assert not barrier.ready()
    barrier.rendered("right", 40)
    assert not barrier.ready()
    barrier.rendered("right", 41)
    assert barrier.ready()


def test_per_camera_capture_waits_before_read_and_keeps_peer(monkeypatch):
    import sys
    monkeypatch.setitem(sys.modules, "env.camera_manager.capture.camera_view",
                        SimpleNamespace(CameraNotReady=type("CameraNotReady", (RuntimeError,), {})))
    scene = object.__new__(shared_world.SharedWorld)
    scene._per_camera = True
    events = []
    scene.env = SimpleNamespace(obs_manager=SimpleNamespace(
        get_obs=lambda **kw: events.append(("read", kw["env_idx_list"])) or {1: {"instruction": "task"}}
    ))
    scene._last_obs = ["peer", None]
    monkeypatch.setattr(shared_world, "_render_camera_products", lambda env, lanes: events.append(("barrier", lanes)))
    monkeypatch.setattr(shared_world, "_training_observation", lambda raw, instruction: "current")
    scene._capture([1])
    assert events == [("barrier", [1]), ("read", [1])]
    assert scene._last_obs == ["peer", "current"]


def test_swh_barrier_times_out_when_product_never_completes(monkeypatch):
    import sys
    from types import ModuleType

    carb = ModuleType("carb")
    carb.eventdispatcher = ModuleType("carb.eventdispatcher")
    carb.eventdispatcher.get_eventdispatcher = lambda: SimpleNamespace(observe_event=lambda **kw: object())
    omni = ModuleType("omni")
    omni.kit = ModuleType("omni.kit")
    omni.kit.app = ModuleType("omni.kit.app")
    omni.kit.app.GLOBAL_EVENT_PRE_UPDATE = "pre"
    omni.usd = ModuleType("omni.usd")
    omni.usd.StageRenderingEventType = SimpleNamespace(NEW_FRAME=1)
    omni.usd.get_context = lambda: SimpleNamespace(get_rendering_event_stream=lambda: SimpleNamespace(
        create_subscription_to_pop_by_type=lambda *args, **kwargs: object()
    ))
    omni.syntheticdata = ModuleType("omni.syntheticdata")
    omni.syntheticdata._syntheticdata = SimpleNamespace(acquire_syntheticdata_interface=lambda: object())
    for name, value in (("carb", carb), ("carb.eventdispatcher", carb.eventdispatcher),
                        ("omni", omni), ("omni.kit", omni.kit), ("omni.kit.app", omni.kit.app),
                        ("omni.usd", omni.usd), ("omni.syntheticdata", omni.syntheticdata)):
        monkeypatch.setitem(sys.modules, name, value)
    calls = []
    view = SimpleNamespace(_render_product_path="camera")
    env = SimpleNamespace(capture_manager=SimpleNamespace(_camera_views=[[view]], num_cams=1),
                          render=lambda: calls.append("render"))
    with pytest.raises(TimeoutError, match="camera products"):
        shared_world._render_camera_products(env, [0])
    assert len(calls) == 30


def test_publish_selected_rigid_preserves_velocity_and_does_not_touch_peers(monkeypatch):
    import sys
    from types import ModuleType

    class Value:
        def __init__(self, value):
            self.value = value

        def clone(self):
            return Value(self.value)

        def __getitem__(self, index):
            assert index == 0
            return self.value

    class Body:
        def __init__(self, name):
            self.name = name
            self.linear, self.angular = Value(3), Value(4)
            self._rigid_prim_view = self

        def get_world_poses(self):
            return Value("position"), Value("orientation")

        def set_world_pose(self, *, position, orientation):
            calls.append(("restore", self.name, position, orientation))

        def get_linear_velocity(self):
            return self.linear

        def get_angular_velocity(self):
            return self.angular

        def set_linear_velocity(self, value):
            self.linear = value

        def set_angular_velocity(self, value):
            self.angular = value

    peer, selected = Body("peer"), Body("selected")
    calls = []

    class XFormPrim:
        @staticmethod
        def set_world_poses(view, *, positions, orientations, usd):
            calls.append((view.name, positions[0], orientations[0], usd))
            view.linear.value = view.angular.value = 0

    isaacsim = ModuleType("isaacsim")
    isaacsim.core = ModuleType("isaacsim.core")
    isaacsim.core.prims = ModuleType("isaacsim.core.prims")
    isaacsim.core.prims.XFormPrim = XFormPrim
    for name, module in (("isaacsim", isaacsim), ("isaacsim.core", isaacsim.core),
                         ("isaacsim.core.prims", isaacsim.core.prims)):
        monkeypatch.setitem(sys.modules, name, module)
    def flush():
        calls.append("flush")
        selected.linear, selected.angular = Value(-1), Value(-1)

    physx = ModuleType("omni.physx")
    physx.get_physx_simulation_interface = lambda: SimpleNamespace(flush_changes=flush)
    monkeypatch.setitem(sys.modules, "omni.physx", physx)
    monkeypatch.setattr(shared_world, "_active_rigid_bodies", lambda scene, lane: {"body": [peer, selected][lane]})
    shared_world._publish_selected_rigid_to_usd(SimpleNamespace(scene_manager=None), [1])
    assert calls == [("selected", "position", "orientation", True), "flush",
                     ("restore", "selected", "position", "orientation")]
    assert (selected.linear.value, selected.angular.value) == (3, 4)
    assert (peer.linear.value, peer.angular.value) == (3, 4)


def test_catalog_rejects_unselected_model_change_before_live_work(monkeypatch):
    from copy import deepcopy

    fixtures = {"Geometry": {}, "Room": {}, "Table": {"static": True}, "Ground": {}, "Background": {}}
    def layout(models):
        return {**deepcopy(fixtures), "Rigid": {"bottle": [
            {"label": f"bottle{i}", "category_idx": model, "scale": [1, 1, 1],
             "physics": {"mass": 0.1}, "visual": {}}
            for i, model in enumerate(models)
        ]}}
    inventory = [layout([0, 2, 5, 22]), layout([25, 41, 50, 55]), layout([0, 2, 59, 60])]
    calls = []
    scene = SimpleNamespace(validate_shared_rigid_layouts=lambda lanes, rows: calls.append((lanes, rows)))
    env = SimpleNamespace(scene_manager=scene, seed_manager=SimpleNamespace(
        seed_info=dict(enumerate(inventory)), get_seed_scene_info=inventory.__getitem__))
    result = shared_world._prepare_shared_catalog(env, fixtures)
    assert set(result) == shared_world._BOTTLE_MODELS
    assert len(calls) == 1 and len(calls[0][1]) == 3
    inventory[2]["Rigid"]["bottle"][0]["physics"]["mass"] = 0.2
    with pytest.raises(ValueError, match="model 0.*inconsistent catalog"):
        shared_world._prepare_shared_catalog(env, fixtures)


def test_shared_pool_rejects_gui_before_launch():
    with pytest.raises(ValueError, match="requires headless mode.*scene queries"):
        shared_world.SharedWorld({"headless": False}, 4)


def test_candidate_eof_logs_reaped_signal_without_replacing_error(monkeypatch, caplog):
    class FakeProcess:
        pid = 12345
        def start(self): pass
    class FakeContext:
        def Process(self, **kwargs): return FakeProcess()
    class FakeFramed:
        def __init__(self, sock): pass
        def send(self, value, deadline): pass
        def recv(self, deadline): raise EOFError()
    monkeypatch.setattr(shared_world.multiprocessing, 'get_context', lambda _: FakeContext())
    monkeypatch.setattr(shared_world, 'FramedSocket', FakeFramed)
    monkeypatch.setattr(shared_world, 'open_pidfd', lambda pid: 999)
    monkeypatch.setattr(shared_world, 'finish_candidate', lambda *a, **kw: (-9, False))
    with pytest.raises(RuntimeError, match='exited without a snapshot'):
        shared_world._prepare_candidate_once({}, [], [], None, float('inf'))
    assert 'pid=12345' in caplog.text
    assert 'exitcode=-9 signal=9 forced_cleanup=False' in caplog.text


def test_extra_capture_marks_only_successful_warm_reset_lanes(cold_world, monkeypatch):
    world = cold_world
    world.task_config = {'shared_world_warm_reset_extra_captures': 1}
    monkeypatch.setattr(shared_world, '_prepare_candidate', lambda *args: [])
    monkeypatch.setattr(world, '_apply_reset', lambda *args: None)
    world.reset([0, 1], [0, 3])
    assert world._warm_reset_pending == set()
    world.env.sim = object()
    world.reset([1], [3])
    assert world._warm_reset_pending == {1}
    assert world._initialized == [True, True]


def test_prestart_and_warm_camera_pending_coexist(cold_world, monkeypatch):
    from robodojo_runtime import candidate_prestart
    world = cold_world
    world.task_config = {'shared_world_warm_reset_extra_captures': 1}
    world._prestart_enabled = True
    created, requests = [], []
    class FakeStandby:
        def __init__(self, config, gpu, n_envs):
            assert n_envs == 2
            created.append(self)
    monkeypatch.setattr(candidate_prestart, 'PrestartedCandidate', FakeStandby)
    monkeypatch.setattr(shared_world, '_prepare_candidate',
                        lambda *args, **kwargs: requests.append(kwargs.get('prestarted')) or [])
    monkeypatch.setattr(world, '_apply_reset', lambda *args: None)
    world.reset([0, 1], [0, 3])
    assert requests == [None] and len(created) == 1
    assert world._warm_reset_pending == set()
    world.env.sim = object()
    world.reset([1], [3])
    assert requests == [None, created[0]] and len(created) == 2
    assert world._warm_reset_pending == {1}
    assert world._prestarted_candidate is created[1]


def test_publish_selected_articulations_to_usd_writes_parent_first_and_restores_physx(monkeypatch):
    import sys
    from types import ModuleType
    import torch

    events = []

    class FakeXFormPrim:
        def __init__(self, prim_paths_expr=None):
            self.path = prim_paths_expr

        def set_world_poses(self, positions=None, orientations=None, usd=False):
            assert isinstance(positions, torch.Tensor) and isinstance(orientations, torch.Tensor)
            events.append(('usd_pose', getattr(self, 'path', 'view_root'), usd,
                           positions.detach().cpu().numpy().tolist(),
                           orientations.detach().cpu().numpy().tolist()))

    prims_mod = ModuleType('isaacsim.core.prims')
    prims_mod.XFormPrim = FakeXFormPrim
    physx_mod = ModuleType('omni.physx')
    physx_mod.get_physx_simulation_interface = lambda: SimpleNamespace(
        flush_changes=lambda: events.append(('flush',))
    )
    for name, mod in [
        ('isaacsim', ModuleType('isaacsim')),
        ('isaacsim.core', ModuleType('isaacsim.core')),
        ('isaacsim.core.prims', prims_mod),
        ('omni', ModuleType('omni')),
        ('omni.physx', physx_mod),
    ]:
        monkeypatch.setitem(sys.modules, name, mod)

    class FakePhysicsView:
        link_paths = [['/World/env_0/art/base/child', '/World/env_0/art/base']]

        def get_link_transforms(self):
            # xyzw order: [x, y, z, qx, qy, qz, qw]
            return np.array([[
                [1.0, 2.0, 3.0, 0.0, 0.0, 0.0, 1.0],
                [0.1, 0.2, 0.3, 0.0, 0.0, 0.5, 0.8660254],
            ]], dtype=np.float32)

        def get_dof_position_targets(self):
            return torch.tensor([[0.1]])

        def get_dof_velocity_targets(self):
            return torch.tensor([[0.2]])

        def get_dof_actuation_forces(self):
            return torch.tensor([[0.3]])

        def set_dof_position_targets(self, v, idx):
            events.append(('drive_pos', v.tolist()))

        def set_dof_velocity_targets(self, v, idx):
            events.append(('drive_vel', v.tolist()))

        def set_dof_actuation_forces(self, v, idx):
            events.append(('drive_force', v.tolist()))

    class FakeArtView:
        _physics_view = FakePhysicsView()
        count = 1
        _device = 'cpu'

        def get_world_poses(self):
            return torch.tensor([[0.1, 0.2, 0.3]]), torch.tensor([[1.0, 0.0, 0.0, 0.0]])

        def set_world_poses(self, positions=None, orientations=None):
            events.append(('physx_root', positions.tolist(), orientations.tolist()))

    art = SimpleNamespace(
        usd_prim_path='/World/env_0/art',
        _articulation_view=FakeArtView(),
        get_linear_velocity=lambda: torch.tensor([0.0, 0.0, 0.0]),
        get_angular_velocity=lambda: torch.tensor([0.0, 0.0, 0.0]),
        get_joint_positions=lambda: torch.tensor([0.5]),
        get_joint_velocities=lambda: torch.tensor([0.0]),
        set_linear_velocity=lambda v: events.append(('lin_vel', v.tolist())),
        set_angular_velocity=lambda v: events.append(('ang_vel', v.tolist())),
        set_joint_positions=lambda v: events.append(('joint_pos', v.tolist())),
        set_joint_velocities=lambda v: events.append(('joint_vel', v.tolist())),
    )
    env = SimpleNamespace(scene_manager=SimpleNamespace(_articulation_objects=[{'a': art}, {}]))
    shared_world._publish_selected_articulations_to_usd(env, [0])

    usd_paths = [e[1] for e in events if e[0] == 'usd_pose']
    assert usd_paths == ['view_root', '/World/env_0/art/base', '/World/env_0/art/base/child']
    assert all(e[2] is True for e in events if e[0] == 'usd_pose')
    # Verify xyzw -> wxyz conversion on base link
    base_event = [e for e in events if e[0] == 'usd_pose' and e[1] == '/World/env_0/art/base'][0]
    np.testing.assert_allclose(base_event[4], [[0.8660254, 0.0, 0.0, 0.5]], atol=1e-5)
    flush_idx = events.index(('flush',))
    assert all(i < flush_idx for i, e in enumerate(events) if e[0] == 'usd_pose')
    assert [e[0] for e in events[flush_idx + 1:]] == [
        'physx_root', 'lin_vel', 'ang_vel', 'joint_pos', 'joint_vel', 'drive_pos', 'drive_vel', 'drive_force'
    ]
