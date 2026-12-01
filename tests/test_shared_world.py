import multiprocessing
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from robodojo_runtime import bridge, shared_world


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


def test_shared_worker_replies_before_kit_shutdown(monkeypatch):
    closing = threading.Event()
    release = threading.Event()

    class Scene:
        def __init__(self, config, count, *, fast_shutdown):
            assert count == 4 and fast_shutdown

        def close(self, clear_cache):
            assert clear_cache
            closing.set()
            release.wait(5)

    monkeypatch.setattr(shared_world, "SharedWorld", Scene)
    owner, worker = multiprocessing.Pipe()
    thread = threading.Thread(target=bridge._worker, args=(worker, {}, 4))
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


def test_cold_reset_before_saved_poses_failure_requires_recreation(cold_world, monkeypatch):
    def fail_before_saved_poses():
        raise RuntimeError("failed before applying saved poses")

    cold_world.env.setup_scene = fail_before_saved_poses
    monkeypatch.setattr(shared_world, "_prepare_candidate", lambda *args: [])
    monkeypatch.setattr(cold_world, "_apply_reset", lambda *args: None)

    with pytest.raises(RuntimeError, match="failed before applying saved poses"):
        cold_world.reset([1, 0], [3, 0])
    assert cold_world.env.fixture_poses == ["offscreen", "offscreen"]
    assert cold_world._initialized == [False, False]

    with pytest.raises(RuntimeError, match="needs to be recreated"):
        cold_world.reset([1, 0], [3, 0])
    with pytest.raises(RuntimeError, match="needs to be recreated"):
        cold_world.get_obs()
    with pytest.raises(RuntimeError, match="needs to be recreated"):
        cold_world.step(None)
    assert cold_world._initialized == [False, False]


@pytest.mark.parametrize("all_unstable", [False, True])
def test_cold_reset_stability_rejection_allows_retry(cold_world, monkeypatch, all_unstable):
    from utils.cluttered_generator import UnStableError

    def check_saved_layout():
        cold_world.env.fixture_poses = ["saved", "saved"]
        if all_unstable:
            raise UnStableError("All scene Unstable Error!")
        cold_world.env.success[1] = False

    cold_world.env.setup_scene = check_saved_layout
    with pytest.raises(UnStableError):
        cold_world.reset([1, 0], [3, 0])
    assert cold_world._initialized == [False, False]
    assert cold_world._fixtures["Table"] == {"static": True}

    def apply_candidate(lanes, layouts, seeds, states):
        assert lanes == [1, 0]
        assert seeds == [3, 0]
        assert cold_world.env.fixture_poses == ["saved", "saved"]

    monkeypatch.setattr(shared_world, "_prepare_candidate", lambda *args: [])
    monkeypatch.setattr(cold_world, "_apply_reset", apply_candidate)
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
    clock = iter([0.0, 31.0])
    monkeypatch.setattr(shared_world.time, "monotonic", lambda: next(clock))
    def not_ready(**kwargs):
        raise CameraNotReady("camera A rgb empty")
    world = object.__new__(shared_world.SharedWorld)
    world.env = SimpleNamespace(render=lambda: None, obs_manager=SimpleNamespace(get_obs=not_ready))
    with pytest.raises(RuntimeError, match="not ready after 1 renders.*camera A rgb empty"):
        world._capture([0])
