"""CPU-only contracts for grouping several shared Worlds behind one VectorEnv."""

import numpy as np
import pytest

from robodojo_runtime import bridge


@pytest.fixture
def workers(monkeypatch):
    created = []
    failures = {}

    class FakeRemote:
        def __init__(self, config, *, n_envs=None):
            self.index = len(created)
            self.config = dict(config)
            self.lanes = n_envs
            self.pid = 7000 + self.index
            self.closed = []
            self.calls = []
            if failures.get('construct') == self.index:
                raise RuntimeError('startup failed')
            created.append(self)

        def call(self, method, *args):
            self.calls.append((method, args))
            if failures.get(method) == self.index:
                raise RuntimeError(f'{method} failed')
            if method == 'world_topology':
                return [{'pid': self.pid, 'lanes': self.lanes}]
            if method == 'get_obs':
                return [{'world': self.index, 'lane': lane} for lane in range(self.lanes)]
            if method == 'reset':
                return None
            if method == 'step':
                actions = args[0]
                assert actions.shape[0] == self.lanes
                return [({'world': self.index, 'lane': lane,
                           'action': actions[lane].copy()},
                          self.index * 10 + lane, lane == 1, lane == 2,
                          {'world': self.index, 'lane': lane})
                        for lane in range(self.lanes)]
            if method == 'check_seeds':
                return [True] * len(args[0])
            raise AssertionError(f'unexpected RPC {method}')

        def close(self, clear_cache=True):
            self.closed.append(clear_cache)

    monkeypatch.setattr(bridge, '_RemoteEnv', FakeRemote)
    return created, failures


def grouped(lanes=2, count=6):
    return bridge.VectorEnv({'shared_world': True,
                             'shared_world_lanes_per_world': lanes},
                            n_envs=count, env_seeds=list(range(count)))


def test_eval_seed_is_world_scoped_and_distinct_from_lane_seeds(workers):
    import pickle

    created, _ = workers
    config = {'shared_world': True, 'shared_world_lanes_per_world': 2,
              'eval_seed': 2, 'layout_rng_seed': 19, 'layout_rng_lane_offset': 7}
    # The same plain mapping also survives the serialization boundary used by Ray.
    config = pickle.loads(pickle.dumps(config))
    env = bridge.VectorEnv(config, n_envs=6, env_seeds=list(range(6)))
    assert [w.config['eval_seed'] for w in created] == [2, 2, 2]
    assert [w.config['layout_rng_lane_offset'] for w in created] == [7, 9, 11]
    assert [w.config['layout_rng_seed'] for w in created] == [19, 19, 19]
    env.reset(env_idx=[1, 4], env_seeds=[10, 11, 12, 13, 14, 15])
    assert [w.config['eval_seed'] for w in created] == [2, 2, 2]
    assert env.env_seeds == [0, 11, 2, 3, 14, 5]
    env.close()


@pytest.mark.parametrize('value', [True, False, -1, 0.0, 1.5, '1', None, [], {}])
def test_invalid_eval_seed_rejected_before_starting_worker(workers, value):
    created, _ = workers
    with pytest.raises(ValueError, match='eval_seed must be a nonnegative integer'):
        bridge.VectorEnv({'shared_world': True, 'eval_seed': value}, n_envs=2, env_seeds=[0, 1])
    assert not created


def test_grouped_actions_observations_and_topology(workers):
    created, _ = workers
    env = grouped()
    assert len(created) == 3
    assert env.world_topology() == [
        {'pid': 7000, 'lanes': 2}, {'pid': 7001, 'lanes': 2},
        {'pid': 7002, 'lanes': 2},
    ]
    assert [[c[0] for c in w.calls].count('world_topology') for w in created] == [1, 1, 1]
    created[1].pid = 7999
    assert env.world_topology()[1] == {'pid': 7999, 'lanes': 2}
    assert [[c[0] for c in w.calls].count('world_topology') for w in created] == [2, 2, 2]
    assert env.get_obs() == [{'world': i // 2, 'lane': i % 2} for i in range(6)]
    actions = np.arange(6 * 3 * 14, dtype=np.float32).reshape(6, 3, 14)
    obs, rewards, terminated, truncated, info = env.step(actions)
    for lane in range(6):
        assert obs[lane]['world'] == lane // 2
        np.testing.assert_array_equal(obs[lane]['action'], actions[lane])
        assert info[lane] == {'world': lane // 2, 'lane': lane % 2}
    np.testing.assert_array_equal(rewards, [0, 1, 10, 11, 20, 21])
    np.testing.assert_array_equal(terminated, [False, True] * 3)
    assert not truncated.any()
    env.close()
    env.close()
    assert [w.closed for w in created] == [[True], [True], [True]]


def test_dictionary_actions_preserve_global_order(workers):
    env = grouped()
    widths = (6, 6, 1, 1)
    parts = {key: np.full((6, 2, width), i + 1, dtype=np.float32)
             for i, (key, width) in enumerate(zip(bridge.JOINT_KEYS, widths))}
    obs, *_ = env.step(parts)
    expected = np.concatenate([parts[key] for key in bridge.JOINT_KEYS], axis=-1)
    for lane in range(6):
        np.testing.assert_array_equal(obs[lane]['action'], expected[lane])
    env.close()


def test_partial_reset_maps_global_indices_and_updates_only_selected_seeds(workers):
    created, _ = workers
    env = grouped()
    env.reset(env_idx=[5, 0, 3], env_seeds=[100, 101, 102, 103, 104, 105])
    calls = [[args for method, args in worker.calls if method == 'reset'] for worker in created]
    assert calls == [[([0], [100])], [([1], [103])], [([1], [105])]]
    assert env.env_seeds == [100, 1, 2, 103, 4, 105]
    env.close()


@pytest.mark.parametrize('method', ['step', 'reset'])
def test_failed_world_invalidates_and_closes_all_workers(workers, method):
    created, failures = workers
    env = grouped()
    failures[method] = 1
    with pytest.raises(RuntimeError, match=f'{method} failed'):
        if method == 'step':
            env.step(np.zeros((6, 1, 14)))
        else:
            env.reset()
    assert all(len(worker.closed) == 1 for worker in created)
    with pytest.raises(RuntimeError):
        env.get_obs()
    env.close()
    assert all(len(worker.closed) == 1 for worker in created)


def test_partial_step_failure_reports_failed_cleanup_and_never_replays(workers, monkeypatch):
    created, failures = workers
    env = grouped()
    failures['step'] = 1
    original = type(created[0]).close

    def fail_close(worker, clear_cache=True):
        original(worker, clear_cache)
        if worker.index == 0:
            raise RuntimeError('injected cleanup failure')

    monkeypatch.setattr(type(created[0]), 'close', fail_close)
    with pytest.raises(RuntimeError, match='step failed') as caught:
        env.step(np.zeros((6, 1, 14)))
    info = caught.value.robodojo_failure
    assert info['phase'] == 'step'
    assert info['state_invalid'] is True
    assert info['cleanup_status'] == 'failed'
    assert info['kit_severity'] == 'unknown'
    assert all(sum(method == 'step' for method, _ in worker.calls) <= 1 for worker in created)
    assert all(len(worker.closed) == 1 for worker in created)
    with pytest.raises(RuntimeError, match='closed'):
        env.step(np.zeros((6, 1, 14)))
    with pytest.raises(RuntimeError):
        env.get_obs()
    with pytest.raises(RuntimeError, match='cleanup previously failed'):
        env.close()
    assert all(len(worker.closed) == 1 for worker in created)


def test_peer_committed_step_is_not_replayed_or_returned_after_failure(workers, monkeypatch):
    import threading

    created, failures = workers
    env = grouped()
    committed = threading.Event()
    original = type(created[0]).call

    def ordered_call(worker, method, *args):
        if method == 'step' and worker.index == 1:
            assert committed.wait(5)
            worker.calls.append((method, args))
            raise RuntimeError('peer failed after commit')
        result = original(worker, method, *args)
        if method == 'step' and worker.index == 0:
            committed.set()
        return result

    monkeypatch.setattr(type(created[0]), 'call', ordered_call)
    with pytest.raises(RuntimeError, match='peer failed after commit') as caught:
        env.step(np.zeros((6, 1, 14)))
    assert caught.value.robodojo_failure['state_invalid'] is True
    assert caught.value.robodojo_failure['cleanup_status'] == 'completed'
    assert sum(method == 'step' for method, _ in created[0].calls) == 1
    assert all(sum(method == 'step' for method, _ in worker.calls) <= 1 for worker in created)
    assert all(worker.closed == [False] for worker in created)
    with pytest.raises(RuntimeError, match='closed'):
        env.step(np.zeros((6, 1, 14)))


def test_partial_startup_failure_closes_already_started_worlds(workers):
    created, failures = workers
    failures['construct'] = 2
    with pytest.raises(RuntimeError, match='startup failed') as caught:
        grouped()
    assert caught.value.robodojo_failure['cleanup_status'] == 'unknown'
    assert len(created) == 2
    assert all(len(worker.closed) == 1 for worker in created)


def test_check_seeds_failure_invalidates_all_grouped_worlds(workers):
    created, failures = workers
    env = grouped()
    failures['check_seeds'] = 0
    with pytest.raises(RuntimeError, match='check_seeds failed') as caught:
        env.check_seeds([1, 2])
    assert caught.value.robodojo_failure['phase'] == 'check_seeds'
    assert caught.value.robodojo_failure['state_invalid'] is True
    assert caught.value.robodojo_failure['cleanup_status'] == 'completed'
    assert all(worker.closed == [False] for worker in created)
    with pytest.raises(RuntimeError, match='closed'):
        env.get_obs()


def test_request_construction_failure_does_not_send_rpc_or_change_group(workers):
    created, _ = workers
    env = grouped()
    with pytest.raises(TypeError):
        env._shared.call('step', None)
    assert all(worker.calls == [] for worker in created)
    assert len(env.get_obs()) == 6
    env.close()


def test_single_world_backwards_compatible(workers):
    created, _ = workers
    env = bridge.VectorEnv({'shared_world': True}, n_envs=4, env_seeds=list(range(4)))
    assert len(created) == 1
    assert env.world_topology() == [{'pid': 7000, 'lanes': 4}]
    assert len(env.get_obs()) == 4
    env.close()
    env.close()
    assert len(created[0].closed) == 1


@pytest.mark.parametrize('lanes,count', [(0, 4), (-1, 4), (3, 4), (5, 4), (1.5, 4), (True, 4)])
def test_invalid_group_size_rejected_before_starting_worker(workers, lanes, count):
    created, _ = workers
    with pytest.raises((ValueError, TypeError)):
        grouped(lanes=lanes, count=count)
    assert created == []


def _cpu_world_process(connection, entered, release, cancelled, lanes):
    """A real spawned process with a controllable blocking step RPC."""
    try:
        while True:
            if not connection.poll(0.1):
                if cancelled.is_set():
                    break
                continue
            command, args = connection.recv()
            if command == 'step':
                entered.set()
                release.wait(10)
                if cancelled.is_set():
                    connection.send((False, 'cancelled'))
                else:
                    actions = args[0]
                    connection.send((True, [({}, float(i), False, False, {})
                                            for i in range(len(actions))]))
            elif command == 'world_topology':
                import os
                connection.send((True, [{'pid': os.getpid(), 'lanes': lanes}]))
            else:
                connection.send((True, None))
    except (EOFError, BrokenPipeError):
        pass
    finally:
        connection.close()


@pytest.mark.parametrize('cancel', [False, True])
def test_spawned_worlds_run_concurrently_and_close_cancels(monkeypatch, cancel):
    import multiprocessing as mp
    import threading

    ctx = mp.get_context('spawn')
    release = ctx.Event()
    spawned = []

    class SpawnRemote:
        def __init__(self, config, *, n_envs):
            self.entered = ctx.Event()
            self.cancelled = ctx.Event()
            self.parent, child = ctx.Pipe()
            self.process = ctx.Process(target=_cpu_world_process,
                                       args=(child, self.entered, release,
                                             self.cancelled, n_envs))
            self.process.start()
            child.close()
            spawned.append(self)

        def call(self, method, *args):
            self.parent.send((method, args))
            ok, result = self.parent.recv()
            if not ok:
                raise RuntimeError(result)
            return result

        def close(self, clear_cache=True):
            self.cancelled.set()
            release.set()
            self.process.join(timeout=5)
            if self.process.is_alive():
                self.process.terminate()
                self.process.join(timeout=5)
                raise AssertionError('CPU test process failed to exit')
            self.parent.close()

    monkeypatch.setattr(bridge, '_RemoteEnv', SpawnRemote)
    env = grouped(lanes=2, count=6)
    outcomes = []

    def step():
        try:
            outcomes.append(env.step(np.zeros((6, 1, 14))))
        except Exception as exc:
            outcomes.append(exc)

    thread = threading.Thread(target=step, daemon=True)
    thread.start()
    try:
        assert all(worker.entered.wait(8) for worker in spawned), 'world RPCs were not concurrent'
        if cancel:
            env.close()
        else:
            release.set()
        thread.join(timeout=8)
        assert not thread.is_alive(), 'group dispatch did not finish'
        assert len(outcomes) == 1
        if cancel:
            assert isinstance(outcomes[0], Exception)
        else:
            assert not isinstance(outcomes[0], Exception)
    finally:
        release.set()
        env.close()
        thread.join(timeout=8)
        for worker in spawned:
            if worker.process.is_alive():
                worker.process.terminate()
                worker.process.join(timeout=5)
    assert all(not worker.process.is_alive() for worker in spawned)

@pytest.mark.parametrize('limit', [1, 2, 3])
def test_reset_concurrency_bound_and_step_unaffected(monkeypatch, limit):
    import threading
    import time
    active = {'reset': 0, 'step': 0}
    maximum = {'reset': 0, 'step': 0}
    lock = threading.Lock()
    class Remote:
        def __init__(self, config, *, n_envs): self.lanes = n_envs
        def call(self, method, *args):
            with lock:
                active[method] += 1
                maximum[method] = max(maximum[method], active[method])
            time.sleep(.08)
            with lock: active[method] -= 1
            if method == 'step': return [({}, 0., False, False, {}) for _ in range(self.lanes)]
        def close(self, clear_cache=True): pass
    monkeypatch.setattr(bridge, '_RemoteEnv', Remote)
    env = bridge.VectorEnv({'shared_world': True, 'shared_world_lanes_per_world': 2,
                            'shared_world_reset_concurrency': limit}, 6, list(range(6)))
    try:
        env.reset()
        env.step(np.zeros((6, 1, 14)))
        assert maximum == {'reset': limit, 'step': 3}
    finally: env.close()


def test_bounded_reset_failure_does_not_dispatch_next_batch(workers):
    created, failures = workers
    env = bridge.VectorEnv({'shared_world': True, 'shared_world_lanes_per_world': 2,
                            'shared_world_reset_concurrency': 1}, 6, list(range(6)))
    failures['reset'] = 1
    with pytest.raises(RuntimeError, match='reset failed'): env.reset()
    assert [[m for m, _ in w.calls] for w in created] == [['reset'], ['reset'], []]
    assert all(w.closed == [False] for w in created)
    assert env.env_seeds == list(range(6))
    env.close()


@pytest.mark.parametrize("first", ["get_obs", "step"])
def test_zero_delay_limits_only_cold_render_dispatch(monkeypatch, workers, first):
    import time
    from threading import Barrier, Lock

    created, _ = workers
    env = bridge.VectorEnv({"shared_world": True, "shared_world_lanes_per_world": 2,
                            "shared_world_capture_mode": "zero_delay", "shared_world_reset_concurrency": 1},
                           6, list(range(6)))
    original = type(created[0]).call
    active = peak = 0
    lock = Lock()
    warm_barrier = None

    def track(remote, method, *args):
        nonlocal active, peak
        if method not in {"step", "get_obs"}:
            return original(remote, method, *args)
        with lock:
            active += 1
            peak = max(peak, active)
        try:
            if warm_barrier is None:
                time.sleep(0.04)
            else:
                warm_barrier.wait(timeout=3)
            return original(remote, method, *args)
        finally:
            with lock:
                active -= 1

    monkeypatch.setattr(type(created[0]), "call", track)
    try:
        env.reset()
        env.world_topology()
        actions = np.zeros((6, 1, 14))
        env.get_obs() if first == "get_obs" else env.step(actions)
        assert peak == 1
        warm_barrier = Barrier(3)
        env.get_obs()
        env.reset(env_idx=[0, 3])
        env.step(actions)
        assert peak == 3
    finally:
        env.close()


@pytest.mark.parametrize('limit', [0, -1, True, 1.5, '1'])
def test_invalid_reset_concurrency_rejected_before_start(workers, limit):
    created, _ = workers
    with pytest.raises(ValueError, match='shared_world_reset_concurrency'):
        bridge.VectorEnv({'shared_world': True, 'shared_world_lanes_per_world': 2,
                          'shared_world_reset_concurrency': limit}, 6, list(range(6)))
    assert not created
