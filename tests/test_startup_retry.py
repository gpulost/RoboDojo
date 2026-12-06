"""Initial shared World replacement, including actual Linux supervisor teardown."""

import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

from robodojo_runtime import bridge
from robodojo_runtime.shared_world import _layout_rngs
from robodojo_runtime.startup_retry import InitialWorldRetry, retryable
from robodojo_runtime.worker_lifecycle import KitLogGateError


def failure(phase="first_observation", category="cold_capture_timeout", **extra):
    error = KitLogGateError("injected Kit Error") if category == "kit_log_gate" else TimeoutError("camera stalled")
    error.robodojo_failure = dict(phase=phase, category=category, state_invalid=True, cleanup_status="completed",
                                  kit_severity="unknown")
    error.robodojo_failure["recognized_kit_severity_counts"] = {
        "complete": True, "error": 0, "fatal": 0, "incomplete_reasons": [],
    }
    error.robodojo_failure.update(extra)
    return error


def cpu_world(channel, config, n_envs):
    """Run a deterministic lane RNG in a real supervisor; no Isaac modules."""
    directory = Path(config["save_dir"])
    directory.mkdir(parents=True, exist_ok=True)
    native = Path(next(arg.split("=", 1)[1] for arg in config["kit_args"].split()
                       if arg.startswith("--/log/file=")))
    assert native.parent.stat().st_mode & 0o777 == 0o700
    first = "attempt_1" in directory.parts
    assert config["_cancel_initial_launch"] is first
    banner = f"[Info] [carb] Logging to file: {native}"
    os.write(1, (banner + "\n").encode())
    if first and config["fault"] == "extra_banner":
        os.write(2, b"[Info] [carb] Logging to file: /another/kit_other.log\n")
    diagnostic = b"2026-01-01T00:00:00Z [5ms] [Error] [cpu.plugin] injected first startup error"
    with native.open("x") as stream:
        stream.write(banner + "\n")
        stream.write(f"2026-01-01T00:00:00Z [0ms] [Info] [omni.kit.app.plugin] Cmd: cpu --/log/file={native}\n")
        stream.write(f"cpu pid {os.getpid()}\n")
        if first and config["fault"] == "double_cmd":
            stream.write(f"2026-01-01T00:00:00Z [1ms] [Info] [omni.kit.app.plugin] Cmd: other --/log/file={native}\n")
        if first and config["fault"] == "kit":
            stream.write(diagnostic.decode() + "\n")
        if first and config["fault"] in ("crlf", "bare_cr", "truncated"):
            body = {"crlf": "[Error] [file-only] failure\r\n",
                    "bare_cr": "previous\r[Error] [file-only] failure\r",
                    "truncated": "[Error] [file-only] failure"}
            stream.write(body[config["fault"]])
        if first and config["fault"] == "unmatched":
            stream.write("[Error] [extra.source] different diagnostic\n")
        if first and config["fault"] == "native_fatal" and config.get("layout_rng_lane_offset", 0) == 0:
            stream.write("[Fatal] [file-only] failure\n")
    if first and config["fault"] == "missing":
        native.unlink()
    (directory / "pid").write_text(str(os.getpid()))
    rngs = _layout_rngs(config, n_envs)
    if not first:
        run_dir = next(p.parent for p in (directory, *directory.parents) if p.name == "attempt_2")
        for path in (run_dir / "attempt_1").rglob("pid"):
            assert not Path("/proc", path.read_text()).exists()
    try:
        if first and config["fault"] in ("kit", "unmatched"):
            os.write(2, diagnostic + b"\n")
        channel.send((True, None))
        while True:
            method, args, *_ = channel.recv()
            if method == "close":
                channel.send((True, None))
                return
            if method == "reset":
                lanes, seeds = args
                episode = [(rngs[lane].randrange(30), rngs[lane].randrange(10**9)) for lane in lanes]
                (directory / "reset.json").write_text(json.dumps([lanes, seeds, episode]))
                channel.send((True, None))
            elif method == "get_obs":
                if (first and config["fault"] in ("camera", "native_fatal", "missing", "crlf", "bare_cr", "truncated", "extra_banner", "double_cmd")
                        and config.get("layout_rng_lane_offset", 0) == config["fault_offset"]):
                    # Parent enforces a deterministic first camera deadline while this RPC stalls.
                    channel.send(("cold_capture_deadline", time.monotonic() + .15))
                    time.sleep(10)
                channel.send((True, [{"source": str(directory), "lane": i} for i in range(n_envs)]))
            else:
                raise AssertionError(method)
    except (EOFError, OSError):
        pass


@pytest.mark.parametrize("count,fault", [(2, "camera"), (2, "kit"), (4, "camera")])
def test_real_supervisor_reaps_attempt_and_replays_seeds(monkeypatch, tmp_path, count, fault, caplog):
    monkeypatch.setattr(bridge, "_worker", cpu_world)
    config = {"shared_world": True, "shared_world_lanes_per_world": 2,
              "shared_world_reset_mode": "reset_dr_fast", "shared_world_startup_retry": True,
              "layout_rng_seed": 20261204, "random": True, "shared_world_reset_concurrency": 1,
              "layout_rng_lane_offset": 3, "save_dir": str(tmp_path), "fault": fault,
              "fault_offset": 3 + count - 2, "shared_world_capture_mode": "zero_delay"}
    config["shared_world_log_monitor"] = {"directory": str(tmp_path), "retention": "rolling"}
    seeds = [50 + lane for lane in range(count)]
    env = bridge.VectorEnv(config, count, seeds)
    try:
        env.reset()
        obs = env.get_obs()
        assert len(obs) == count and all("attempt_2" in Path(o["source"]).parts for o in obs)
        roots = sorted(tmp_path.glob("startup_*/attempt_*"))
        assert len(roots) == 2
        first = sorted(roots[0].rglob("reset.json"))
        second = sorted(roots[1].rglob("reset.json"))
        if fault == "camera":
            assert len(first) == len(second) == count // 2
            assert [p.read_bytes() for p in first] == [p.read_bytes() for p in second]
        assert len(list(roots[0].rglob("pid"))) == count // 2
        assert all(not Path("/proc", p.read_text()).exists() for p in roots[0].rglob("pid"))
        logs = list(tmp_path.glob("startup_*/**/kit-*/kit_*.log"))
        assert len(logs) == count and len({p.read_text() for p in logs}) == count
        assert "checking cleanup for one replacement" in caplog.text
        assert ("cold_capture_timeout" if fault == "camera" else "Kit Error") in caplog.text
    finally:
        env.close(False)
    assert all(not Path("/proc", p.read_text()).exists() for p in tmp_path.rglob("pid"))


class Owner:
    def __init__(self, index, execute):
        self.index = index
        self.execute = execute
        self.calls = []
        self.closed = 0

    def call(self, method, *args):
        self.calls.append((method, args))
        return self.execute(self.index, method, *args)

    def close(self, clear_cache):
        self.closed += 1


@pytest.fixture(autouse=True)
def isolated_output(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)


def create_env(**cfg):
    return bridge.VectorEnv({"shared_world": True, "shared_world_reset_mode": "reset_dr_fast",
                             "shared_world_startup_retry": True, "shared_world_log_monitor": {
                                 "retention": "rolling", "directory": os.getcwd()}, **cfg}, 2, [40, 50])


@pytest.mark.parametrize("barrier", ["partial", "second_reset", "topology", "check_seeds", "step", "observation"])
def test_consumed_retry_window(monkeypatch, barrier):
    owners = []
    fail = False

    def execute(index, method, *args):
        if fail:
            raise failure()
        if method == "step":
            return [({}, 0, False, False, {})] * 2
        return []

    def create(config, n_envs):
        owners.append(Owner(len(owners), execute))
        return owners[-1]

    monkeypatch.setattr(bridge, "_RemoteEnv", create)
    env = create_env()
    env.reset(env_idx=[0] if barrier == "partial" else None)
    if barrier == "second_reset":
        env.reset()
    elif barrier == "topology":
        env.world_topology()
    elif barrier == "check_seeds":
        env.check_seeds([1])
    elif barrier == "step":
        env.step(np.zeros((2, 1, 14)))
    elif barrier == "observation":
        env.get_obs()
    fail = True
    with pytest.raises(TimeoutError):
        env.get_obs()
    assert len(owners) == 1
    env.close(False)


def test_failed_step_never_reissued(monkeypatch):
    owners = []
    def execute(index, method, *args):
        if method == "step":
            raise failure("step", "timeout")
    def create(config, n_envs):
        owners.append(Owner(len(owners), execute))
        return owners[-1]
    monkeypatch.setattr(bridge, "_RemoteEnv", create)
    env = create_env()
    env.reset()
    with pytest.raises(TimeoutError):
        env.step(np.zeros((2, 1, 14)))
    assert len(owners) == 1
    assert [c[0] for c in owners[0].calls] == ["reset", "step"]
    env.close(False)


def test_no_entropy_replay(monkeypatch):
    monkeypatch.setattr(bridge, "_RemoteEnv", lambda *a, **kw: pytest.fail("already spawned"))
    with pytest.raises(ValueError, match="layout_rng_seed"):
        create_env(random=True)


@pytest.mark.parametrize("extra", [{"cleanup_status": "unknown"}, {"cleanup_status": "failed"},
                                   {"state_invalid": False}, {"secondary_kit_events": [{"kit_severity": "fatal"}]},
                                   {"unobserved_peer_worlds": [1]}, {"secondary_failures": [{}]}])
def test_ambiguous_or_partial_failure_rejected(extra):
    assert not retryable(failure(**extra), "first_observation")


def test_only_complete_single_recognized_kit_error_can_retry():
    counts = {"error": 1, "fatal": 0, "complete": True, "incomplete_reasons": []}
    def eligible(**changes):
        return retryable(failure("startup", "kit_log_gate", kit_severity="error",
                                 recognized_kit_severity_counts={**counts, **changes}), "startup")
    assert eligible()
    assert not eligible(complete=False)
    assert not eligible(fatal=1)
    assert not eligible(error=2)
    assert not eligible(incomplete_reasons=["storage_mismatch"])
    assert not retryable(failure(recognized_kit_severity_counts=None), "first_observation")
    assert not retryable(failure("startup", "initialization_timeout"), "startup")
    assert not retryable(RuntimeError("Kit Error"), "startup")


def test_concurrent_close_before_swap_cancels_replacement():
    entered = threading.Event()
    released = threading.Event()
    created = []
    class Closing(Owner):
        def close(self, clear_cache):
            if not self.closed:
                self.closed += 1
                entered.set()
                assert released.wait(5)
    def execute(index, method, *args):
        if method == "get_obs":
            raise failure()
    def create(attempt):
        created.append(Closing(attempt, execute))
        return created[-1]
    env = InitialWorldRetry(create, 2, lambda _: True)
    env.call("reset", [0, 1], [7, 8])
    with ThreadPoolExecutor(1) as pool:
        future = pool.submit(env.call, "get_obs")
        assert entered.wait(5)
        env.close(False)
        released.set()
        with pytest.raises(TimeoutError):
            future.result(5)
    assert len(created) == 1


def test_exhausted_retry_keeps_first_failure_and_retires_replacement():
    owners = []
    def execute(index, method, *args):
        if method == "get_obs":
            if index == 2:
                raise ValueError("failure from replacement")
            raise failure()
    def create(attempt):
        owners.append(Owner(attempt, execute))
        return owners[-1]
    env = InitialWorldRetry(create, 2, lambda _: True)
    env.call("reset", [0, 1], [7, 8])
    with pytest.raises(ValueError, match="failure from replacement") as caught:
        env.call("get_obs")
    assert caught.value.robodojo_initial_failure["category"] == "cold_capture_timeout"
    assert owners[0].closed and owners[1].closed
    with pytest.raises(RuntimeError, match="closed"):
        env.call("step", [])
    assert len(owners) == 2


@pytest.mark.parametrize("option", ["--/log/file=/tmp/kit_fixed.log", '--/log/file "/tmp/kit_fixed.log"'])
def test_fixed_kit_file_never_reopened(monkeypatch, option):
    monkeypatch.setattr(bridge, "_RemoteEnv", lambda *a, **kw: pytest.fail("already spawned"))
    with pytest.raises(ValueError, match="/log/file"):
        create_env(kit_args=option)


def test_unknown_peer_error_blocks_group_rebuild(monkeypatch):
    from threading import Barrier
    together = Barrier(2)
    worlds = []
    def create(config, n_envs):
        i = len(worlds)
        def execute(index, method, *args):
            if method == "get_obs":
                together.wait(3)
                if index == 0:
                    raise failure()
                raise ValueError("peer asset failure")
        worlds.append(Owner(i, execute))
        return worlds[-1]
    monkeypatch.setattr(bridge, "_RemoteEnv", create)
    env = create_env(shared_world_lanes_per_world=1)
    env.reset()
    with pytest.raises((ValueError, TimeoutError)):
        env.get_obs()
    assert len(worlds) == 2 and all(world.closed for world in worlds)
    env.close(False)


def test_replacement_constructor_stays_within_initialization_budget(monkeypatch):
    started = threading.Event()
    def create(cfg, n_envs, initialization_deadline=None):
        if started.is_set():
            pytest.fail("launched after total deadline")
        started.set()
        time.sleep(.02)
        raise failure("startup", "timeout")
    monkeypatch.setattr(bridge, "_RemoteEnv", create)
    from robodojo_runtime.startup_retry import InitialWorldLogs
    monkeypatch.setattr(InitialWorldLogs, "confirm", lambda *_: True)
    with pytest.raises(TimeoutError, match="budget expired") as caught:
        create_env(shared_world_initialization_timeout_s=.005)
    assert caught.value.robodojo_initial_failure["phase"] == "startup"


def test_owner_close_failure_prevents_replacement():
    class BrokenClose(Owner):
        def close(self, clear_cache):
            raise OSError("cleanup not proven")
    def execute(index, method, *args):
        if method == "get_obs":
            raise failure()
    def create(attempt):
        assert attempt == 1
        return BrokenClose(attempt, execute)
    env = InitialWorldRetry(create, 2, lambda _: True)
    env.call("reset", [0, 1], [1, 2])
    with pytest.raises(OSError, match="cleanup not proven") as caught:
        env.call("get_obs")
    assert caught.value.robodojo_initial_failure["category"] == "cold_capture_timeout"
    with pytest.raises(RuntimeError, match="closed"):
        env.call("get_obs")


def test_first_reset_replays_requested_lane_order_and_seeds_once():
    owners = []
    def execute(index, method, *args):
        if index == 1:
            raise failure("reset", "timeout")
        return [index, method]
    def create(attempt):
        owners.append(Owner(attempt, execute))
        return owners[-1]
    env = InitialWorldRetry(create, 2, lambda _: True)
    requested = ([1, 0], [50, 40])
    assert env.call("reset", *requested) == [2, "reset"]
    assert env.call("get_obs") == [2, "get_obs"]
    assert owners[0].calls[0] == owners[1].calls[0] == ("reset", requested)
    assert owners[0].closed == 1
    env.close(False)


def test_missing_or_malformed_provenance_preserves_worker_exception():
    error = TimeoutError("no usable provenance")
    error.robodojo_failure = None
    assert not retryable(error, "first_observation")
    assert not retryable(failure(recognized_kit_severity_counts={"fatal": 1}), "first_observation")


def test_failure_after_successful_constructor_retry_retires_owner():
    def execute(index, method, *args):
        raise ValueError("replacement reset rejected")
    owner = Owner(2, execute)
    def create(attempt):
        if attempt == 1:
            raise failure("startup", "timeout")
        return owner
    env = InitialWorldRetry(create, 2, lambda _: True)
    with pytest.raises(ValueError, match="replacement reset rejected") as caught:
        env.call("reset", [0, 1], [7, 8])
    assert owner.closed and caught.value.robodojo_initial_failure["phase"] == "startup"
    with pytest.raises(RuntimeError, match="closed"):
        env.call("get_obs")


def test_real_camera_timeout_with_native_only_fatal_keeps_original(monkeypatch, tmp_path):
    monkeypatch.setattr(bridge, "_worker", cpu_world)
    env = create_env(save_dir=str(tmp_path), random=True, layout_rng_seed=19, fault="native_fatal", fault_offset=0)
    try:
        env.reset()
        with pytest.raises(TimeoutError) as caught:
            env.get_obs()
        info = caught.value.robodojo_failure
        assert info["category"] == "cold_capture_timeout"
        assert info["recognized_kit_severity_counts"]["complete"]
        assert info["recognized_kit_severity_counts"]["fatal"] == 0
        assert not list(tmp_path.glob("startup_*/attempt_2"))
        log, = tmp_path.rglob("kit_*.log")
        assert "[Fatal] [file-only] failure" in log.read_text()
    finally:
        env.close(False)


def test_disabled_gate_cannot_recover(monkeypatch):
    monkeypatch.setattr(bridge, "_RemoteEnv", lambda *a, **kw: pytest.fail("already spawned"))
    with pytest.raises(ValueError, match="rolling"):
        create_env(shared_world_log_monitor=False)


@pytest.mark.parametrize("fault", ["missing", "unmatched", "crlf", "bare_cr", "truncated", "extra_banner", "double_cmd"])
def test_missing_or_unmatched_native_evidence_propagates_original(monkeypatch, tmp_path, fault):
    monkeypatch.setattr(bridge, "_worker", cpu_world)
    config = dict(save_dir=str(tmp_path), random=True, layout_rng_seed=19, fault=fault, fault_offset=0)
    if fault == "unmatched":
        with pytest.raises(KitLogGateError):
            create_env(**config)
    else:
        env = create_env(**config)
        try:
            env.reset()
            with pytest.raises(TimeoutError) as caught:
                env.get_obs()
            assert caught.value.robodojo_failure["category"] == "cold_capture_timeout"
        finally:
            env.close(False)
    assert not list(tmp_path.glob("startup_*/attempt_2"))


def test_file_only_fatal_in_successful_group_peer_vetoes_camera_retry(monkeypatch, tmp_path):
    monkeypatch.setattr(bridge, "_worker", cpu_world)
    env = create_env(shared_world_lanes_per_world=1, shared_world_reset_concurrency=1,
                     save_dir=str(tmp_path), random=True, layout_rng_seed=19, fault="native_fatal",
                     fault_offset=1, shared_world_capture_mode="zero_delay")
    try:
        env.reset()
        with pytest.raises(TimeoutError):
            env.get_obs()
        sources = list(tmp_path.rglob("kit_*.log"))
        assert len(sources) == 2 and sum("[Fatal]" in p.read_text() for p in sources) == 1
        assert not list(tmp_path.glob("startup_*/attempt_2"))
    finally:
        env.close(False)


@pytest.mark.parametrize("lanes", [1, 2])
@pytest.mark.parametrize("delayed_attempt", [1, 2])
def test_slow_log_preparation_cannot_start_world_past_deadline(monkeypatch, lanes, delayed_attempt):
    from robodojo_runtime.startup_retry import InitialWorldLogs
    starts = []
    now = time.monotonic()
    monkeypatch.setattr(bridge.time, "monotonic", lambda: now)
    def prepare(logs, config):
        nonlocal now
        if f"attempt_{delayed_attempt}" in Path(config["save_dir"]).parts:
            now += 2
        return config
    def create(config, n_envs, initialization_deadline=None):
        starts.append(config["save_dir"])
        assert now < initialization_deadline
        raise failure("startup", "timeout")
    monkeypatch.setattr(InitialWorldLogs, "prepare", prepare)
    monkeypatch.setattr(InitialWorldLogs, "confirm", lambda *_: True)
    monkeypatch.setattr(bridge, "_RemoteEnv", create)
    with pytest.raises(TimeoutError, match="budget expired"):
        create_env(shared_world_lanes_per_world=lanes, shared_world_initialization_timeout_s=1.)
    assert len(starts) == delayed_attempt - 1


def _native_entry_marker(channel, config, n_envs):
    Path(config["marker"]).touch()


def test_start_live_rechecks_deadline_after_handshake(tmp_path):
    import multiprocessing
    import socket
    from robodojo_runtime.worker_lifecycle import FramedSocket, _start_live

    gate, child_gate = socket.socketpair()
    parent, child = socket.socketpair()
    marker = tmp_path / "native-entered"
    deadline = time.monotonic() + .25
    live = multiprocessing.get_context("spawn").Process(target=_start_live,
        args=(child_gate, child, _native_entry_marker, 1, os.getpid(), None, None, None, deadline))
    with gate, child_gate, parent, child:
        live.start()
        try:
            gate.settimeout(5)
            assert gate.recv(1) == b"R"
            time.sleep(max(0, deadline - time.monotonic()) + .02)
            gate.sendall(b"S")
            FramedSocket(parent).send({"marker": str(marker)}, time.monotonic() + 5)
            live.join(5)
            assert live.exitcode == 0 and not marker.exists()
        finally:
            if live.is_alive():
                live.kill()
                live.join(5)
            live.close()


def test_close_during_replacement_construction_prevents_replay_rpc():
    creating = threading.Event()
    finish = threading.Event()
    owners = []
    def execute(index, method, *args):
        if method == "get_obs" and index == 1:
            raise failure()
    def create(attempt):
        if attempt == 2:
            creating.set()
            assert finish.wait(5)
        owners.append(Owner(attempt, execute))
        return owners[-1]
    env = InitialWorldRetry(create, 2, lambda _: True)
    env.call("reset", [0, 1], [7, 8])
    with ThreadPoolExecutor(2) as pool:
        rpc = pool.submit(env.call, "get_obs")
        assert creating.wait(5)
        close = pool.submit(env.close, False)
        assert env._closing.wait(5)
        finish.set()
        with pytest.raises(TimeoutError):
            rpc.result(5)
        close.result(5)
    assert len(owners) == 2 and not owners[1].calls and owners[1].closed


def test_close_after_replacement_reset_blocks_following_observation():
    reset_active = threading.Event()
    finish = threading.Event()
    owners = []
    def execute(index, method, *args):
        if index == 1 and method == "get_obs":
            raise failure()
        if index == 2 and method == "reset":
            reset_active.set()
            assert finish.wait(5)
    def create(attempt):
        owners.append(Owner(attempt, execute))
        return owners[-1]
    env = InitialWorldRetry(create, 2, lambda _: True)
    env.call("reset", [0, 1], [7, 8])
    with ThreadPoolExecutor(1) as pool:
        rpc = pool.submit(env.call, "get_obs")
        assert reset_active.wait(5)
        env.close(False)
        finish.set()
        with pytest.raises(RuntimeError, match="closed"):
            rpc.result(5)
    assert [method for method, _ in owners[1].calls] == ["reset"]


@pytest.mark.parametrize("value", [None, 1, [], {}])
def test_invalid_kit_args_rejected_before_shell_parsing(monkeypatch, value):
    import shlex

    monkeypatch.setattr(shlex, "split", lambda _: pytest.fail("invalid option reached shlex"))
    with pytest.raises(ValueError, match="kit_args to be a string"):
        create_env(kit_args=value)


@pytest.mark.parametrize("monitor", [
    {"retention": "rolling", "directory": None},
    {"retention": "rolling", "directory": "relative"},
    {"retention": "rolling"},
    {"retention": "rolling", "directory": "/tmp", "unknown": 1},
    {"retention": "rolling", "directory": "/tmp", "max_bytes": 0},
])
def test_invalid_log_gate_config_rejected_before_creating_artifacts(monkeypatch, monitor):
    from robodojo_runtime.startup_retry import InitialWorldLogs

    monkeypatch.setattr(InitialWorldLogs, "prepare", lambda *_: pytest.fail("invalid config reached filesystem"))
    with pytest.raises(ValueError, match="shared_world_log_monitor"):
        create_env(shared_world_log_monitor=monitor)
