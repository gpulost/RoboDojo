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


def test_failed_candidate_keeps_episode_bookkeeping(monkeypatch):
    scene = object.__new__(shared_world.SharedWorld)
    scene.env = SimpleNamespace(
        num_envs=4, sim=object(), seed_manager=SimpleNamespace(get_seed_scene_info=lambda seed: seed),
    )
    scene._closed = False
    scene._usable = True
    scene._initialized = [True] * 4
    scene._truncated = [True, False, False, True]
    scene._last_obs = [0, 1, 2, 3]
    scene.random = False
    scene.task_config = {}
    scene._fixtures = None
    monkeypatch.setattr(shared_world, "_validate_layouts", lambda layouts, fixtures: None)

    def reject(config, layouts, seeds):
        assert layouts == seeds == [7, 5]
        raise RuntimeError("UnStableError")

    monkeypatch.setattr(shared_world, "_prepare_candidate", reject)
    with pytest.raises(RuntimeError, match="UnStableError"):
        scene.reset([3, 1], [7, 5])
    assert scene._usable
    assert scene._truncated == [True, False, False, True]
    assert scene._last_obs == [0, 1, 2, 3]
