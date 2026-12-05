# Copyright 2026 The RPent Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Exercise the shared worker and candidate lifecycle without Isaac or CUDA."""

import ctypes
import multiprocessing
import os
import random
import signal
import socket
import struct
import sys
import threading
import time
from contextlib import suppress
from pathlib import Path
from queue import Queue
from types import SimpleNamespace
from typing import NamedTuple

import numpy as np
import pytest

from robodojo_runtime import bridge, shared_world
from robodojo_runtime.worker_lifecycle import (
    FramedSocket, _guard_parent_death, _supervise, _wait_supervisor_exit, open_pidfd, shared_timeouts,
)

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="Linux process ownership")

_WORKER = bridge._worker
_CANDIDATE_WORKER = shared_world._candidate_worker
_HANGING_SEED = 13
_CLEANUP_ALLOWANCE = 6
_UNCLOSED_WORLD = None


@pytest.mark.parametrize("value", [0, -1, float('inf'), float('nan'), True, '30'])
def test_candidate_close_timeout_validation(value):
    assert shared_timeouts({})['candidate_close'] == 30
    with pytest.raises(ValueError, match='candidate_close'):
        shared_timeouts({'shared_world_timeouts': {'candidate_close': value}})


def test_candidate_close_timeout_override():
    assert shared_timeouts({'shared_world_timeouts': {'candidate_close': 1.25}})['candidate_close'] == 1.25


@pytest.mark.parametrize('value', [0, -1, float('inf'), float('nan'), True, '180'])
def test_camera_timeout_validation(value):
    with pytest.raises(ValueError, match='shared_world_camera_timeout_s'):
        shared_timeouts({'shared_world_camera_timeout_s': value})


def test_camera_budget_expands_default_rpc_or_rejects_conflict():
    assert shared_timeouts({})['call'] == 120
    assert shared_timeouts({'shared_world_camera_timeout_s': 180})['call'] == 210
    with pytest.raises(ValueError, match='call must exceed'):
        shared_timeouts({'shared_world_camera_timeout_s': 180, 'shared_world_timeouts': {'call': 180}})
    assert shared_timeouts({'shared_world_camera_timeout_s': 180,
                            'shared_world_timeouts': {'call': 300}})['call'] == 300


def _deadline_probe_worker(channel, config, n_envs):
    channel.send((True, None))
    method, args, deadline = channel.recv()
    channel.send((True, (method, args, deadline, time.monotonic())))
    method, args, deadline = channel.recv()
    assert method == 'close'
    channel.send((True, None))


def test_shared_worker_transmits_real_monotonic_rpc_deadline():
    from robodojo_runtime.worker_lifecycle import SharedWorker
    worker = SharedWorker(_deadline_probe_worker, {'shared_world_camera_timeout_s': 180}, 1)
    try:
        before = time.monotonic()
        method, args, deadline, child_now = worker.call('probe', 42)
        assert (method, args) == ('probe', (42,))
        assert before <= child_now < deadline <= before + 211
        assert deadline - child_now > 200
    finally:
        worker.close(False)


def _cold_capture_worker(channel, config, n_envs):
    class RenderWorld(_CpuWorld):
        def get_obs(self):
            if not config["stall"]:
                time.sleep(.3)
            self._cold_tiled_capture_pending = True
            self._capture([0])
            time.sleep(.3)
            return [0]

        def _store_capture(self, lanes, raw, pending):
            (self.directory / "stored-observation").touch()

    def render(*args, **kwargs):
        assert kwargs["cold"]
        (Path(config["test_directory"]) / "native-render-entered").touch()
        if config["stall"]:
            # PyDLL retains the GIL for the entire native call. Python signal
            # handlers and watchdog threads inside this process cannot rescue it.
            ctypes.PyDLL(None).poll(None, 0, config.get("stall_ms", 10000))
        return {}

    shared_world.zero_delay.capture_once = render
    shared_world.SharedWorld = RenderWorld
    _WORKER(channel, config, n_envs)


@pytest.mark.parametrize("stall", [True, False])
def test_owner_enforces_only_the_cold_capture_budget(tmp_path, stall):
    from robodojo_runtime.worker_lifecycle import SharedWorker

    config = _config(tmp_path, stall=stall, shared_world_capture_mode="zero_delay",
                     shared_world_camera_timeout_s=.2, timeouts={"call": 9, "startup": 8})
    worker = SharedWorker(_cold_capture_worker, config, 1)
    try:
        if stall:
            started = time.monotonic()
            with pytest.raises(TimeoutError, match="cold zero_delay camera capture"):
                worker.call("get_obs")
            assert time.monotonic() - started < 4
            _assert_reaped(_read_process(tmp_path / "live.pid"))
            _assert_reaped(_read_process(tmp_path / "supervisor.pid"))
            assert not (tmp_path / "stored-observation").exists()
            with pytest.raises(RuntimeError, match="closed"):
                worker.call("get_obs")
        else:
            # Non-camera work before and after the capture exceeds the camera budget.
            assert worker.call("get_obs") == [0]
            assert (tmp_path / "stored-observation").is_file()
        assert (tmp_path / "native-render-entered").is_file()
    finally:
        worker.close(False)


def test_default_camera_budget_enforced_during_gil_holding_native_capture(tmp_path):
    """Omitting the camera override must still bound a blocked cold frame."""
    from robodojo_runtime.worker_lifecycle import SharedWorker, camera_timeout

    config = _config(tmp_path, stall=True, stall_ms=45000,
                     shared_world_capture_mode="zero_delay",
                     timeouts={"call": 60, "startup": 8})
    assert "shared_world_camera_timeout_s" not in config
    assert camera_timeout(config) == 30
    worker = SharedWorker(_cold_capture_worker, config, 1)
    started = time.monotonic()
    try:
        with pytest.raises(TimeoutError, match="cold zero_delay camera capture"):
            worker.call("get_obs")
        assert 29 <= time.monotonic() - started < 37
        assert (tmp_path / "native-render-entered").is_file()
        assert not (tmp_path / "stored-observation").exists()
        _assert_reaped(_read_process(tmp_path / "live.pid"))
        _assert_reaped(_read_process(tmp_path / "supervisor.pid"))
        with pytest.raises(RuntimeError, match="closed"):
            worker.call("get_obs")
    finally:
        worker.close(False)


def _initialization_budget_worker(channel, config, n_envs):
    directory = Path(config["test_directory"])
    time.sleep(config.get("startup_delay", 0))
    channel.send((True, None))
    while True:
        request = channel.recv()
        method = request[0]
        with (directory / "calls").open("a") as stream:
            stream.write(method + "\n")
        if method == "close":
            channel.send((True, None))
            return
        time.sleep(config.get(method + "_delay", 0))
        channel.send((True, [0] if method in ("get_obs", "step") else None))


@pytest.mark.parametrize("value", [0, -1, float("inf"), float("nan"), True, "5"])
def test_initialization_budget_validation(value):
    from robodojo_runtime.worker_lifecycle import initialization_timeout
    assert initialization_timeout({}) is None
    assert initialization_timeout({"shared_world_initialization_timeout_s": None}) is None
    with pytest.raises(ValueError, match="shared_world_initialization_timeout_s"):
        initialization_timeout({"shared_world_initialization_timeout_s": value})


@pytest.mark.parametrize("phase", ["startup", "reset", "first_observation"])
def test_initialization_budget_bounds_each_phase(tmp_path, phase):
    from robodojo_runtime.worker_lifecycle import SharedWorker
    delays = {"startup": "startup_delay", "reset": "reset_delay", "first_observation": "get_obs_delay"}
    config = _config(tmp_path, shared_world_initialization_timeout_s=2.5,
                     timeouts={"startup": 8, "reset": 8, "call": 8}, **{delays[phase]: 8})
    started = time.monotonic()
    worker = None
    try:
        if phase == "startup":
            with pytest.raises(TimeoutError, match="initialization timed out during startup") as caught:
                SharedWorker(_initialization_budget_worker, config, 1)
        else:
            worker = SharedWorker(_initialization_budget_worker, config, 1)
            if phase == "first_observation":
                worker.call("reset", [0], [7])
            with pytest.raises(TimeoutError, match="initialization timed out") as caught:
                worker.call("reset", [0], [7]) if phase == "reset" else worker.call("get_obs")
        assert caught.value.robodojo_failure["phase"] == phase
        assert caught.value.robodojo_failure["category"] == "initialization_timeout"
        assert caught.value.robodojo_failure["state_invalid"] is True
        assert time.monotonic() - started < 7
    finally:
        if worker is not None:
            worker.close(False)


def test_initialization_budget_is_cumulative_and_includes_idle(tmp_path):
    from robodojo_runtime.worker_lifecycle import SharedWorker
    config = _config(tmp_path, startup_delay=.25, reset_delay=.25,
                     shared_world_initialization_timeout_s=2.5,
                     timeouts={"startup": 8, "reset": 8, "call": 8})
    worker = SharedWorker(_initialization_budget_worker, config, 1)
    try:
        worker.call("reset", [0], [7])
        time.sleep(max(0, worker._initialization_deadline - time.monotonic()) + .1)
        # There is intentionally no background idle watchdog.
        assert worker._process.is_alive()
        with pytest.raises(TimeoutError, match="first_observation") as caught:
            worker.call("get_obs")
        assert caught.value.robodojo_failure["category"] == "initialization_timeout"
        # The expired call is rejected before it can reach the World.
        assert (tmp_path / "calls").read_text().splitlines() == ["reset"]
    finally:
        worker.close(False)


def test_existing_phase_timeout_can_expire_before_initialization_budget(tmp_path):
    from robodojo_runtime.worker_lifecycle import SharedWorker
    config = _config(tmp_path, reset_delay=5, shared_world_initialization_timeout_s=10,
                     timeouts={"startup": 8, "reset": .25, "call": 8})
    worker = SharedWorker(_initialization_budget_worker, config, 1)
    try:
        with pytest.raises(TimeoutError, match="Timed out in RoboDojo shared world reset") as caught:
            worker.call("reset", [0], [7])
        assert type(caught.value) is TimeoutError
        assert caught.value.robodojo_failure["category"] == "timeout"
        assert any("existing phase and camera timeouts can expire earlier" in note
                   for note in caught.value.__notes__)
    finally:
        worker.close(False)


@pytest.mark.parametrize("first_method", ["get_obs", "step"])
def test_initialization_budget_ends_after_first_observation(tmp_path, first_method):
    from robodojo_runtime.worker_lifecycle import SharedWorker
    config = _config(tmp_path, shared_world_initialization_timeout_s=2,
                     timeouts={"startup": 8, "reset": 8, "call": 8})
    worker = SharedWorker(_initialization_budget_worker, config, 1)
    try:
        worker.call("reset", [0], [7])
        assert worker.call(first_method) == [0]
        time.sleep(max(0, worker._initialization_deadline - time.monotonic()) + .1)
        assert worker.call("get_obs") == [0]
    finally:
        worker.close(False)


def test_initialization_budget_bounds_blocked_cold_capture(tmp_path):
    from robodojo_runtime.worker_lifecycle import SharedWorker
    config = _config(tmp_path, stall=True, stall_ms=10000,
                     shared_world_capture_mode="zero_delay",
                     shared_world_initialization_timeout_s=2.5,
                     shared_world_camera_timeout_s=10,
                     timeouts={"call": 15, "startup": 8})
    worker = SharedWorker(_cold_capture_worker, config, 1)
    try:
        with pytest.raises(TimeoutError, match="initialization timed out") as caught:
            worker.call("get_obs")
        assert caught.value.robodojo_failure["category"] == "initialization_timeout"
        assert caught.value.robodojo_failure["phase"] == "first_observation"
        assert (tmp_path / "native-render-entered").is_file()
        assert not (tmp_path / "stored-observation").exists()
    finally:
        worker.close(False)


def test_camera_timeout_can_expire_before_initialization_budget(tmp_path):
    from robodojo_runtime.worker_lifecycle import SharedWorker, _ColdCaptureTimeout
    config = _config(tmp_path, stall=True, stall_ms=10000,
                     shared_world_capture_mode="zero_delay",
                     shared_world_initialization_timeout_s=8,
                     shared_world_camera_timeout_s=.25,
                     timeouts={"call": 9, "startup": 8})
    worker = SharedWorker(_cold_capture_worker, config, 1)
    try:
        with pytest.raises(_ColdCaptureTimeout) as caught:
            worker.call("get_obs")
        assert type(caught.value) is _ColdCaptureTimeout
        assert caught.value.robodojo_failure["category"] == "cold_capture_timeout"
        assert any("existing phase and camera timeouts can expire earlier" in note
                   for note in caught.value.__notes__)
    finally:
        worker.close(False)


def _failing_rpc_worker(channel, config, n_envs):
    channel.send((True, None))
    method, *_ = channel.recv()
    assert method == config["failed_method"]
    metadata = {"version": 1, "reset_safety": ("audited_candidate_precommit"
                if config["resident_usable"] else "unknown")}
    metadata = config.get("wire_metadata", metadata)
    channel.send((False, config.get("error_detail", "injected native failure"), metadata))
    # A surviving owner must be able to close only a transactionally safe reset.
    if config["resident_usable"] and method == "reset":
        method, *_ = channel.recv()
        assert method == "close"
        channel.send((True, None))


@pytest.mark.parametrize("method,usable,invalid,phase", [
    ("step", False, True, "step"),
    ("get_obs", True, True, "first_observation"),
    ("reset", False, True, "reset"),
    ("reset", True, False, "reset"),
])
def test_worker_failure_metadata_and_invalidation(tmp_path, method, usable, invalid, phase):
    from robodojo_runtime.worker_lifecycle import SharedWorker

    config = _config(tmp_path, failed_method=method, resident_usable=usable,
                     timeouts={"call": 5, "reset": 5, "startup": 8})
    worker = SharedWorker(_failing_rpc_worker, config, 1)
    try:
        with pytest.raises(RuntimeError, match="injected native failure") as caught:
            worker.call(method)
        assert caught.value.robodojo_failure == {
            "phase": phase, "category": "worker_error", "state_invalid": invalid,
            "cleanup_status": "completed" if invalid else "not_attempted", "kit_severity": "unknown",
        }
        if invalid:
            with pytest.raises(RuntimeError, match="closed"):
                worker.call(method)
    finally:
        worker.close(False)


@pytest.mark.parametrize("wire", [True, None, {},
    {"version": 2, "reset_safety": "audited_candidate_precommit"},
    {"version": 1, "reset_safety": "unknown"}])
def test_reset_unknown_wire_and_spoofed_traceback_fail_closed(tmp_path, wire):
    from robodojo_runtime.worker_lifecycle import SharedWorker

    config = _config(tmp_path, failed_method="reset", resident_usable=True,
                     wire_metadata=wire, error_detail="_CandidateUnstable: spoofed text",
                     timeouts={"reset": 5, "startup": 8})
    worker = SharedWorker(_failing_rpc_worker, config, 1)
    try:
        with pytest.raises(RuntimeError, match="spoofed text") as caught:
            worker.call("reset")
        assert caught.value.robodojo_failure["state_invalid"] is True
        with pytest.raises(RuntimeError, match="closed"):
            worker.call("reset")
    finally:
        worker.close(False)


def test_abort_failure_is_remembered_and_close_cannot_claim_success():
    from robodojo_runtime.worker_lifecycle import SharedWorker

    worker = SharedWorker.__new__(SharedWorker)
    worker._cleanup_failure = None
    worker._state = threading.Lock()
    worker._done = threading.Event()
    worker._done.set()
    worker._closed = True
    worker._busy = False
    worker._timeouts = {"close": 1}

    def bad_shutdown(*, force):
        raise RuntimeError("injected cleanup failure")

    worker._shutdown = bad_shutdown
    error = RuntimeError("original failure")
    assert not worker._abort(error)
    with pytest.raises(RuntimeError, match="cleanup previously failed"):
        worker.close(False)


def _reported_failure_worker(channel, config, n_envs):
    channel.send((True, None))
    method, *_ = channel.recv()
    assert method == "step"
    channel.send((False, "injected worker failure", {"version": 1, "reset_safety": "unknown"}))
    method, *_ = channel.recv()
    assert method == "close"
    Path(config["test_directory"], "orderly-close-request").touch()
    if config["mode"] == "hang":
        time.sleep(10)
    elif config["mode"] == "reject":
        channel.send((False, "injected close rejection"))
    elif config["mode"] == "slow":
        channel.send((True, None))
        time.sleep(2.2)
    else:
        channel.send((True, None))


@pytest.mark.parametrize("mode", ["ok", "hang", "reject"])
def test_reported_worker_failure_gets_bounded_orderly_close(tmp_path, mode):
    from robodojo_runtime.worker_lifecycle import SharedWorker

    config = _config(tmp_path, mode=mode, timeouts={"startup": 8, "call": 5, "close": .5})
    worker = SharedWorker(_reported_failure_worker, config, 1)
    start = time.monotonic()
    try:
        with pytest.raises(RuntimeError, match="injected worker failure") as caught:
            worker.call("step")
        assert (tmp_path / "orderly-close-request").is_file()
        assert caught.value.robodojo_failure["state_invalid"] is True
        assert caught.value.robodojo_failure["cleanup_status"] == "completed"
        assert bool(getattr(caught.value, "__notes__", [])) == (mode != "ok")
        assert time.monotonic() - start < 6
        with pytest.raises(RuntimeError, match="closed"):
            worker.call("step")
    finally:
        worker.close(False)


def test_reported_failure_cleanup_has_own_budget_after_initialization_deadline(tmp_path):
    from robodojo_runtime.worker_lifecycle import SharedWorker

    config = _config(tmp_path, mode="slow", shared_world_initialization_timeout_s=2,
                     timeouts={"startup": 8, "call": 5, "close": 4})
    worker = SharedWorker(_reported_failure_worker, config, 1)
    try:
        with pytest.raises(RuntimeError, match="injected worker failure") as caught:
            worker.call("step")
        assert time.monotonic() > worker._initialization_deadline
        assert caught.value.robodojo_failure["category"] == "worker_error"
        assert caught.value.robodojo_failure["cleanup_status"] == "completed"
        assert not getattr(caught.value, "__notes__", [])
    finally:
        worker.close(False)


def test_no_second_call_enters_between_failed_reply_and_abort():
    from robodojo_runtime.worker_lifecycle import SharedWorker

    worker = SharedWorker.__new__(SharedWorker)
    worker._state = threading.Lock()
    worker._closed = worker._busy = False
    worker._first_observation_pending = False
    worker._initialization_deadline = None
    worker._timeouts = {"call": 5, "reset": 5, "close": 1}
    worker._done = threading.Event()
    worker._pass_deadline = False
    entered_abort = threading.Event()
    resume = threading.Event()
    calls = []
    errors = []
    worker._request = lambda *args: calls.append(args) or (False, "failed step", False)

    def block_abort(error):
        entered_abort.set()
        assert resume.wait(5)
        return True

    worker._abort = block_abort

    def first_call():
        try:
            worker.call("step")
        except RuntimeError as error:
            errors.append(error)

    thread = threading.Thread(target=first_call)
    thread.start()
    try:
        assert entered_abort.wait(5)
        with pytest.raises(RuntimeError, match="closed"):
            worker.call("step")
        assert [call[0] for call in calls] == ["step", "close"]
    finally:
        resume.set()
        thread.join(5)
    assert not thread.is_alive()
    assert len(errors) == 1 and errors[0].robodojo_failure["state_invalid"] is True


def test_observation_phase_changes_before_owner_lock_is_released():
    from robodojo_runtime.worker_lifecycle import SharedWorker

    worker = SharedWorker.__new__(SharedWorker)
    worker._closed = worker._busy = False
    worker._first_observation_pending = True
    worker._initialization_deadline = None
    worker._timeouts = {"call": 5, "reset": 5, "close": 1}
    worker._done = threading.Event()
    worker._pass_deadline = False
    calls = []

    class AuditedLock:
        def __init__(self):
            self.lock = threading.Lock()

        def __enter__(self):
            self.lock.acquire()

        def __exit__(self, *_):
            if calls and not worker._busy and not worker._closed:
                assert worker._first_observation_pending is False
            self.lock.release()

    worker._state = AuditedLock()

    def request(*args):
        calls.append(args)
        return (True, []) if len(calls) == 1 else (False, "observation failure", {})

    worker._request = request
    worker._abort = lambda error: True
    assert worker.call("get_obs") == []
    with pytest.raises(RuntimeError) as caught:
        worker.call("get_obs")
    assert caught.value.robodojo_failure["phase"] == "observation"


def _death_test_candidate(channel):
    # A native-library descendant that does not register a guard models the
    # boundary of PR_SET_PDEATHSIG; it must not be mistaken for a protected tree.
    descendant = multiprocessing.get_context("spawn").Process(target=_block)
    descendant.start()
    channel.send((os.getpid(), descendant.pid))
    _block()


def _death_test_live(channel, config, n_envs):
    parent, child = socket.socketpair()
    candidate = multiprocessing.get_context("spawn").Process(
        target=shared_world._start_candidate,
        args=(child, _death_test_candidate, os.getpid()),
    )
    candidate.start()
    child.close()
    candidate_channel = FramedSocket(parent)
    candidate_channel.send(())
    candidate_pid, descendant_pid = candidate_channel.recv(time.monotonic() + 5)
    channel.send((os.getpid(), candidate_pid, descendant_pid))
    _block()


def test_supervisor_sigkill_stops_live_and_candidate():
    from multiprocessing.connection import wait

    control, supervisor_control = socket.socketpair()
    live_socket, supervisor_live = socket.socketpair()
    supervisor = multiprocessing.get_context("spawn").Process(
        target=_supervise, args=(supervisor_control, supervisor_live, _death_test_live, 1)
    )
    supervisor.start()
    supervisor_control.close()
    supervisor_live.close()
    fds = []
    try:
        live_channel = FramedSocket(live_socket)
        live_channel.send({})
        live_pid, candidate_pid, descendant_pid = live_channel.recv(time.monotonic() + 10)
        fds = [open_pidfd(live_pid), open_pidfd(candidate_pid), open_pidfd(descendant_pid)]
        os.kill(supervisor.pid, signal.SIGKILL)
        supervisor.join(5)
        assert supervisor.exitcode == -signal.SIGKILL
        for fd in fds[:2]:
            assert wait([fd], timeout=5), "owned process survived supervisor death"
        assert not wait([fds[2]], timeout=0.2), "unregistered descendant unexpectedly exited"
    finally:
        for fd in fds:
            with suppress(ProcessLookupError):
                signal.pidfd_send_signal(fd, signal.SIGKILL)
            os.close(fd)
        if supervisor.is_alive():
            supervisor.kill()
            supervisor.join(5)
        supervisor.close()
        control.close()
        live_socket.close()


def test_parent_death_before_registration_is_detected(tmp_path):
    from multiprocessing.connection import wait

    ready_r, ready_w = os.pipe()
    gate_r, gate_w = os.pipe()
    parent = os.fork()
    if parent == 0:
        os.close(ready_r)
        os.close(gate_w)
        expected = os.getpid()
        child = os.fork()
        if child == 0:
            os.close(ready_w)
            os.read(gate_r, 1)
            _guard_parent_death(expected)
            (tmp_path / "unguarded").touch()
            os._exit(0)
        os.write(ready_w, str(child).encode())
        _block()
    os.close(ready_w)
    os.close(gate_r)
    fd = None
    try:
        child = int(os.read(ready_r, 32))
        fd = open_pidfd(child)
        os.kill(parent, signal.SIGKILL)
        os.waitpid(parent, 0)
        os.write(gate_w, b"x")
        assert wait([fd], timeout=5)
        assert not (tmp_path / "unguarded").exists()
    finally:
        if fd is not None:
            with suppress(ProcessLookupError):
                signal.pidfd_send_signal(fd, signal.SIGKILL)
            os.close(fd)
        os.close(ready_r)
        os.close(gate_w)


def test_supervisor_wait_requires_process_exit_not_sentinel_eof():
    """Sentinel readability alone does not imply waitpid can reap a child."""
    from multiprocessing.connection import wait

    read_fd, write_fd = os.pipe()
    child = os.fork()
    if child == 0:
        os.close(read_fd)
        os.close(write_fd)
        time.sleep(0.5)
        os._exit(0)
    os.close(write_fd)
    process = SimpleNamespace(pid=child, exitcode=None)
    try:
        assert wait([read_fd], timeout=1)  # EOF can precede process exit.
        assert not _wait_supervisor_exit(process, 0.05)
        assert _wait_supervisor_exit(process, 2)
        waited, status = os.waitpid(child, os.WNOHANG)
        assert waited == child and os.waitstatus_to_exitcode(status) == 0
        child = None
    finally:
        os.close(read_fd)
        if child is not None:
            with suppress(ProcessLookupError):
                os.kill(child, signal.SIGKILL)
            os.waitpid(child, 0)


class _ProcessIdentity(NamedTuple):
    pid: int
    start_time: int
    parent: int
    group: int


def _process_identity(pid):
    try:
        stat = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
    except FileNotFoundError:
        return None
    return _ProcessIdentity(pid, int(stat[19]), int(stat[1]), int(stat[2]))


def _record_process(path, pid, *, parent=None):
    identity = _process_identity(pid)
    if parent is not None:
        assert identity.parent == parent, f"Unexpected parent for process {pid}"
    pending = path.with_suffix(".tmp")
    pending.write_text(" ".join(map(str, identity)))
    pending.replace(path)


def _read_process(path):
    return _ProcessIdentity(*map(int, path.read_text().split()))


def _still_present(identity):
    current = _process_identity(identity.pid)
    return current is not None and current.start_time == identity.start_time


def _assert_reaped(identity):
    assert not _still_present(identity), f"Process {identity.pid} was not reaped"


def _wait_for_file(path):
    deadline = time.monotonic() + 5
    while not path.exists() and time.monotonic() < deadline:
        time.sleep(0.01)
    assert path.exists(), f"Process did not create {path.name}"


def _block():
    while True:
        signal.pause()


def _sentinel(ready, signaled):
    signal.signal(signal.SIGTERM, lambda *_: signaled.touch())
    ready.touch()
    _block()


def _layout(_seed):
    return {
        "Rigid": {
            "bottle": [
                {"label": f"bottle{i}", "category_idx": model}
                for i, model in enumerate((0, 2, 5, 22))
            ]
        },
        "Geometry": {},
        "Room": {},
        "Table": {"static": True},
        "Ground": {},
        "Background": {},
    }


class _CpuWorld(shared_world.SharedWorld):
    def __init__(self, config, n_envs, *, fast_shutdown):
        assert fast_shutdown
        self.directory = Path(config["test_directory"])
        self.hang = config.get("test_hang")
        _record_process(self.directory / "live.pid", os.getpid())
        _record_process(
            self.directory / "supervisor.pid", os.getppid(), parent=config["test_owner_pid"]
        )
        if self.hang == "startup":
            _block()
        if self.hang == "close_during_reset":
            def record_termination(*_):
                (self.directory / "live-terminating").touch()

            signal.signal(signal.SIGTERM, record_termination)

        self.task_config = config
        self.random = config.get("test_random", False)
        self._closed = False
        self._layout_rngs = [random.Random(1000 + lane) for lane in range(n_envs)]
        self._usable = True
        self._fixtures = self._gpu = None
        self._initialized = [True] * n_envs
        self._terminated = [False] * n_envs
        self._truncated = [False] * n_envs
        self._last_obs = [None] * n_envs
        self.observations = [0] * n_envs
        self.env = SimpleNamespace(
            sim=object(),
            num_envs=n_envs,
            seed_manager=SimpleNamespace(get_seed_scene_info=_layout, seed_info=list(range(10))),
            scene_manager=SimpleNamespace(validate_shared_rigid_layouts=lambda *_: None),
        )

    def reset(self, lanes, seeds):
        if self.hang == "live_exits":
            def exit_after_candidate_starts():
                _wait_for_file(self.directory / f"candidate-{seeds[0]}.pid")
                os._exit(29)

            threading.Thread(target=exit_after_candidate_starts, daemon=True).start()
        super().reset(lanes, seeds)

    def _apply_reset(self, lanes, layouts, seeds, states):
        for lane, seed, (state, instruction) in zip(lanes, seeds, states, strict=True):
            assert state == seed and instruction == f"Test seed {seed}."
            self.observations[lane] = seed

    def get_obs(self):
        self._require_usable()
        if self.hang == "call":
            (self.directory / "call-started").touch()
            _block()
        return self.observations

    def rng_snapshot(self):
        return [rng.getstate() for rng in self._layout_rngs]

    def set_retry_mode(self, mode):
        self.task_config["test_camera_retry"] = mode

    def close(self, clear_cache):
        if self.hang == "close":
            (self.directory / "close-started").touch()
            _block()


class _CpuCandidate:
    def __init__(self, config, *, n_envs, fast_shutdown, gpu):
        assert fast_shutdown
        self.env = SimpleNamespace(config=config, obs_manager=SimpleNamespace())

    def close(self, clear_cache):
        if self.env.config.get("test_camera_retry") in ("close_error", "success_close_error", "ordinary_close_error", "unstable_close_error"):
            raise ValueError("injected candidate close failure")
        delay = self.env.config.get("test_candidate_close_delay", 0)
        if delay:
            (Path(self.env.config["test_directory"]) / "candidate-close-started").touch()
            time.sleep(delay)
            (Path(self.env.config["test_directory"]) / "candidate-close-completed").touch()


def _settle_candidate(env, layouts, seeds):
    seed = seeds[0]
    directory = Path(env.config["test_directory"])
    hanging = seed == env.config.get("test_hang_candidate")
    if hanging:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
    _record_process(directory / f"candidate-{seed}.pid", os.getpid())
    mode = env.config.get("test_camera_retry")
    if mode:
        from robodojo_runtime.camera_readiness import CandidateCameraTimeout
        previous = sorted(directory.glob("camera-attempt-*.pid"))
        if previous:
            _assert_reaped(_read_process(previous[-1]))
        _record_process(directory / f"camera-attempt-{len(previous)}.pid", os.getpid())
        if mode == "unrelated":
            raise RuntimeError("Candidate camera was not ready after 20 attempts")
        if mode == "ordinary_close_error":
            raise ValueError("original candidate failure")
        if mode in ("unstable_close_error", "unstable_fixed", "stability_always"):
            raise shared_world._CandidateUnstable([0], "UnStableError: unstable fixture")
        if mode in ("always", "close_error") or (mode == "once" and not previous):
            raise CandidateCameraTimeout("test structured timeout")
    if hanging:
        _block()
    time.sleep(env.config.get("test_candidate_delay", 0))
    env.seeds = seeds
    env.obs_manager.instruction = [f"Test seed {seed}." for seed in seeds]


def _cpu_candidate_worker(connection, config, layouts, seeds, gpu):
    shared_world.NativeEnv = _CpuCandidate
    shared_world._reset_validated = _settle_candidate
    shared_world._export_state = lambda env, lane: env.seeds[lane]
    _CANDIDATE_WORKER(connection, config, layouts, seeds, gpu)


def _cpu_worker(connection, config, n_envs):
    shared_world.SharedWorld = _CpuWorld
    shared_world._candidate_worker = _cpu_candidate_worker
    mode = config.get("test_hang")
    if mode == "partial_reply":
        send = connection.send

        def send_partial_reply(message):
            if message == (True, None):
                send(message)
                return
            # Emulate a worker stalling mid-send on a larger framed message.
            connection.socket.sendall(struct.pack("!Q", 32768) + b"partial")
            (Path(config["test_directory"]) / "call-started").touch()
            _block()

        connection.send = send_partial_reply
    elif mode == "blocked_request":
        def block_reads():
            (Path(config["test_directory"]) / "call-started").touch()
            _block()

        connection.recv = block_reads
    elif mode == "close_before_ack":
        receive = connection.recv

        def stall_close():
            message = receive()
            if message[0] == "close":
                (Path(config["test_directory"]) / "close-started").touch()
                _block()
            return message

        connection.recv = stall_close
    _WORKER(connection, config, n_envs)


def _config(directory, **options):
    timeouts = {"startup": 4, "call": 0.4, "reset": 5, "candidate": 4, "close": 1}
    timeouts.update(options.pop("timeouts", {}))
    return {
        "shared_world": True,
        "shared_world_timeouts": timeouts,
        "test_directory": str(directory),
        "test_owner_pid": os.getpid(),
        **options,
    }


def _create(config):
    return bridge.VectorEnv(config, 2, [0, 0])


def _assert_bounded(start, config, operation):
    limit = config["shared_world_timeouts"][operation] + _CLEANUP_ALLOWANCE
    assert time.monotonic() - start < limit, f"{operation} exceeded {limit} seconds"


def _startup_timeout(directory):
    config = _config(directory, test_hang="startup", timeouts={"startup": 2})
    start = time.monotonic()
    with pytest.raises(TimeoutError):
        _create(config)
    _assert_bounded(start, config, "startup")
    _assert_reaped(_read_process(directory / "live.pid"))


def _call_timeout(directory, hang="call"):
    config = _config(directory, test_hang=hang)
    env = _create(config)
    try:
        live = _read_process(directory / "live.pid")
        start = time.monotonic()
        with pytest.raises(TimeoutError):
            if hang == "blocked_request":
                env.step(np.zeros((2, 32768, 14), dtype=np.float32))
            else:
                env.get_obs()
        _assert_bounded(start, config, "call")
        assert (directory / "call-started").is_file()
        _assert_reaped(live)
        with pytest.raises(RuntimeError, match="closed"):
            env.get_obs()
    finally:
        env.close(False)
        env.close(False)


def _slow_reset(directory):
    config = _config(directory, test_candidate_delay=0.6)
    env = _create(config)
    try:
        start = time.monotonic()
        env.reset(env_idx=[1], env_seeds=[0, 7])
        assert config["shared_world_timeouts"]["call"] < time.monotonic() - start
        assert env.env_seeds == [0, 7]
        assert env.get_obs() == [0, 7]
        _assert_reaped(_read_process(directory / "candidate-7.pid"))
    finally:
        env.close(False)


def _candidate_close_deadline(directory, timeout, delay, succeeds):
    config = _config(directory, test_candidate_close_delay=delay,
                     timeouts={"reset": 8, "candidate": 4, "candidate_close": timeout})
    env = _create(config)
    try:
        start = time.monotonic()
        if succeeds:
            env.reset(env_idx=[1], env_seeds=[0, 7])
            assert env.get_obs() == [0, 7]
            assert time.monotonic() - start >= delay
        else:
            with pytest.raises(RuntimeError, match="Could not safely clean up RoboDojo reset candidate"):
                env.reset(env_idx=[1], env_seeds=[0, 7])
            with pytest.raises(RuntimeError, match="needs to be recreated"):
                env.get_obs()
            assert not (directory / "candidate-close-completed").exists()
        assert (directory / "candidate-close-started").is_file()
        if succeeds:
            assert (directory / "candidate-close-completed").is_file()
        _assert_reaped(_read_process(directory / "candidate-7.pid"))
    finally:
        env.close(False)
    _assert_reaped(_read_process(directory / "live.pid"))


def _camera_retry(directory, mode):
    config = _config(directory, test_camera_retry=mode, timeouts={"reset": 12, "candidate": 10})
    env = _create(config)
    try:
        if mode == "once":
            env.reset(env_idx=[1], env_seeds=[0, 7])
            assert env.env_seeds == [0, 7]
            assert env.get_obs() == [0, 7]
            assert len(list(directory.glob("camera-attempt-*.pid"))) == 2
        else:
            with pytest.raises(RuntimeError, match="structured timeout" if mode == "always" else "not ready"):
                env.reset(env_idx=[1], env_seeds=[0, 7])
            assert env.env_seeds == [0, 0]
            with pytest.raises(RuntimeError, match="closed"):
                env.get_obs()
            assert len(list(directory.glob("camera-attempt-*.pid"))) == (2 if mode == "always" else 1)
    finally:
        env.close(False)


def _unknown_random_camera_failure_invalidates(directory):
    config = _config(directory, test_random=True, test_camera_retry="always", timeouts={"reset": 12, "candidate": 10})
    env = _create(config)
    try:
        with pytest.raises(RuntimeError, match="structured timeout"):
            env.reset(env_idx=[1], env_seeds=[0, 7])
        assert env.env_seeds == [0, 0]
        with pytest.raises(RuntimeError, match="closed"):
            env.get_obs()
    finally:
        env.close(False)


def _candidate_with_close_error(directory, mode):
    env = _create(_config(directory, test_camera_retry=mode, timeouts={"reset": 12, "candidate": 10}))
    try:
        with pytest.raises(RuntimeError, match="Could not safely clean up RoboDojo reset candidate") as exc:
            env.reset(env_idx=[1], env_seeds=[0, 7])
        if mode == "ordinary_close_error":
            assert "original candidate failure" in str(exc.value)
        if mode == "close_error":
            assert "test structured timeout" in str(exc.value)
        if mode == "unstable_close_error":
            assert "_CandidateCleanupError" in str(exc.value) and "UnStableError" in str(exc.value)
            (directory / "unstable-cleanup-error.txt").write_text(str(exc.value))
        assert len(list(directory.glob("camera-attempt-*.pid"))) == 1
        with pytest.raises(RuntimeError, match="needs to be recreated"):
            env.get_obs()
    finally:
        env.close(False)


def _fixed_unstable_ipc(directory):
    env = _create(_config(directory, test_camera_retry="unstable_fixed", timeouts={"reset": 12, "candidate": 10}))
    try:
        with pytest.raises(RuntimeError, match="UnStableError") as exc:
            env.reset(env_idx=[1], env_seeds=[0, 7])
        assert "_CandidateUnstable" in str(exc.value)
        assert len(list(directory.glob("camera-attempt-*.pid"))) == 1
        (directory / "fixed-unstable-error.txt").write_text(str(exc.value))
    finally:
        env.close(False)


def _random_stability_exhaustion_ipc(directory):
    env = _create(_config(directory, test_random=True, test_camera_retry="stability_always", timeouts={"reset": 15, "candidate": 12}))
    try:
        before = env._shared.call("rng_snapshot")
        with pytest.raises(RuntimeError, match="RandomSceneUnstableExhausted") as exc:
            env.reset(env_idx=[1], env_seeds=[0, 7])
        assert "UnStableError" not in str(exc.value)
        assert len(list(directory.glob("camera-attempt-*.pid"))) == 8
        assert env._shared.call("rng_snapshot") == before
        assert env.get_obs() == [0, 0]
    finally:
        env.close(False)


def _candidate_timeout(directory):
    config = _config(
        directory, test_hang_candidate=_HANGING_SEED, timeouts={"candidate": 1.5, "reset": 12}
    )
    env = _create(config)
    try:
        start = time.monotonic()
        with pytest.raises(RuntimeError, match="Timed out preparing RoboDojo reset candidate"):
            env.reset(env_idx=[1], env_seeds=[0, _HANGING_SEED])
        _assert_bounded(start, config, "candidate")
        _assert_reaped(_read_process(directory / f"candidate-{_HANGING_SEED}.pid"))
        assert env.env_seeds == [0, 0]
        with pytest.raises(RuntimeError, match="closed"):
            env.reset(env_idx=[1], env_seeds=[0, 8])
    finally:
        env.close(False)


def _reset_timeout(directory):
    config = _config(
        directory, test_hang_candidate=_HANGING_SEED, timeouts={"reset": 2, "candidate": 20}
    )
    ready = directory / "peer-ready"
    signaled = directory / "peer-signaled"
    # A process in the caller's session outside the supervisor's worker tree.
    sentinel = multiprocessing.get_context("spawn").Process(
        target=_sentinel, args=(ready, signaled)
    )
    sentinel.start()
    try:
        _record_process(directory / "peer.pid", sentinel.pid)
        _wait_for_file(ready)
        env = _create(config)
        try:
            live = _read_process(directory / "live.pid")
            start = time.monotonic()
            with pytest.raises(TimeoutError):
                env.reset(env_idx=[1], env_seeds=[0, _HANGING_SEED])
            _assert_bounded(start, config, "reset")
            candidate = _read_process(directory / f"candidate-{_HANGING_SEED}.pid")
            assert candidate.parent == live.pid
            assert candidate.group == live.group == live.pid
            _assert_reaped(candidate)
            _assert_reaped(live)
            assert env.env_seeds == [0, 0]
            assert sentinel.is_alive()
            assert not signaled.exists()
        finally:
            env.close(False)
    finally:
        sentinel.kill()
        sentinel.join(2)
        sentinel.close()


def _unexpected_live_exit(directory):
    config = _config(directory, test_hang="live_exits", test_hang_candidate=_HANGING_SEED)
    env = _create(config)
    try:
        live = _read_process(directory / "live.pid")
        start = time.monotonic()
        with pytest.raises(RuntimeError, match="exited during reset"):
            env.reset(env_idx=[1], env_seeds=[0, _HANGING_SEED])
        _assert_bounded(start, config, "reset")
        candidate = _read_process(directory / f"candidate-{_HANGING_SEED}.pid")
        assert candidate.parent == live.pid
        _assert_reaped(candidate)
        _assert_reaped(live)
        assert env.env_seeds == [0, 0]
    finally:
        env.close(False)


def _owner_exits(directory):
    global _UNCLOSED_WORLD
    _UNCLOSED_WORLD = _create(_config(directory))
    assert _UNCLOSED_WORLD.get_obs() == [0, 0]


def _close_timeout(directory, hang="close"):
    config = _config(directory, test_hang=hang)
    env = _create(config)
    try:
        live = _read_process(directory / "live.pid")
        start = time.monotonic()
        with pytest.raises(TimeoutError):
            env.close(False)
        _assert_bounded(start, config, "close")
        assert (directory / "close-started").is_file()
        _assert_reaped(live)
    finally:
        env.close(False)


def _close_during_reset(directory):
    config = _config(
        directory,
        test_hang="close_during_reset",
        test_hang_candidate=_HANGING_SEED,
        timeouts={"reset": 20, "candidate": 20},
    )
    env = _create(config)
    reset_result = Queue()
    close_result = Queue()

    def reset():
        try:
            env.reset(env_idx=[1], env_seeds=[0, _HANGING_SEED])
        except Exception as error:
            reset_result.put(error)
        else:
            reset_result.put(None)

    reset_thread = threading.Thread(target=reset, daemon=True)
    reset_thread.start()
    close_thread = None
    try:
        live = _read_process(directory / "live.pid")
        supervisor = _read_process(directory / "supervisor.pid")
        marker = directory / f"candidate-{_HANGING_SEED}.pid"
        _wait_for_file(marker)
        candidate = _read_process(marker)

        def close_and_check_reaped():
            start = time.monotonic()
            env.close(False)
            _assert_bounded(start, config, "close")
            for process in (candidate, live, supervisor):
                _assert_reaped(process)

        def close_in_thread():
            try:
                close_and_check_reaped()
            except Exception as error:
                close_result.put(error)
            else:
                close_result.put(None)

        close_thread = threading.Thread(target=close_in_thread, daemon=True)
        close_thread.start()
        _wait_for_file(directory / "live-terminating")
        assert _still_present(live)
        close_and_check_reaped()
        close_error = close_result.get(timeout=2)
        assert close_error is None, repr(close_error)
        error = reset_result.get(timeout=2)
        assert isinstance(error, RuntimeError) and "closed" in str(error), repr(error)
        assert env.env_seeds == [0, 0]
    finally:
        env.close(False)
        reset_thread.join(2)
        if close_thread is not None:
            close_thread.join(2)


def _exercise(scenario, directory, args):
    # Isolate the caller and sentinel from pytest if a regression signals the wrong group.
    os.setsid()
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    bridge._worker = _cpu_worker
    scenario(directory, *args)


def _cleanup_failed_scenario(directory):
    # Use a pidfd so test cleanup cannot target a process that reused an owned PID.
    for path in directory.glob("*.pid"):
        identity = _read_process(path)
        try:
            fd = open_pidfd(identity.pid)
        except ProcessLookupError:
            continue
        try:
            if _still_present(identity):
                if hasattr(signal, "pidfd_send_signal"):
                    signal.pidfd_send_signal(fd, signal.SIGKILL)
                elif os.uname().machine in {"x86_64", "aarch64"}:
                    libc = ctypes.CDLL(None, use_errno=True)
                    libc.syscall(424, fd, signal.SIGKILL, None, 0)  # pidfd_send_signal
        except ProcessLookupError:
            pass
        finally:
            os.close(fd)


@pytest.mark.parametrize(
    ("scenario", "args"),
    [
        pytest.param(_startup_timeout, (), id="startup-timeout"),
        pytest.param(_call_timeout, (), id="call-timeout"),
        pytest.param(_call_timeout, ("partial_reply",), id="partial-reply-timeout"),
        pytest.param(_call_timeout, ("blocked_request",), id="blocked-request-timeout"),
        pytest.param(_slow_reset, (), id="slow-reset"),
        pytest.param(_candidate_close_deadline, (1.5, 0.3, True), id="candidate-graceful-close"),
        pytest.param(_candidate_close_deadline, (0.3, 3.0, False), id="candidate-forced-close"),
        pytest.param(_camera_retry, ("once",), id="camera-timeout-retry"),
        pytest.param(_camera_retry, ("always",), id="camera-retry-exhausted"),
        pytest.param(_camera_retry, ("unrelated",), id="camera-like-error-not-retried"),
        pytest.param(_unknown_random_camera_failure_invalidates, (), id="unknown-random-camera-failure"),
        pytest.param(_candidate_with_close_error, ("close_error",), id="camera-timeout-close-error"),
        pytest.param(_candidate_with_close_error, ("success_close_error",), id="success-close-error"),
        pytest.param(_candidate_with_close_error, ("ordinary_close_error",), id="ordinary-error-and-close-error"),
        pytest.param(_candidate_with_close_error, ("unstable_close_error",), id="unstable-and-close-error"),
        pytest.param(_fixed_unstable_ipc, (), id="fixed-unstable-ipc"),
        pytest.param(_random_stability_exhaustion_ipc, (), id="random-stability-exhaustion-ipc"),
        pytest.param(_candidate_timeout, (), id="candidate-timeout"),
        pytest.param(_reset_timeout, (), id="reset-timeout"),
        pytest.param(_unexpected_live_exit, (), id="live-exits-with-active-candidate"),
        pytest.param(_owner_exits, (), id="owner-exits-without-close"),
        pytest.param(_close_timeout, ("close_before_ack",), id="close-timeout-before-ack"),
        pytest.param(_close_timeout, (), id="close-timeout-after-ack"),
        pytest.param(_close_during_reset, (), id="close-during-reset"),
    ],
)
def test_shared_worker_lifecycle(tmp_path, scenario, args):
    context = multiprocessing.get_context("spawn")
    process = context.Process(target=_exercise, args=(scenario, tmp_path, args))
    process.start()
    complete = False
    try:
        process.join(18)
        assert process.exitcode is not None, "Lifecycle call exceeded the test watchdog"
        assert process.exitcode == 0, f"Lifecycle scenario exited with code {process.exitcode}"
        for path in tmp_path.glob("*.pid"):
            _assert_reaped(_read_process(path))
        complete = True
    finally:
        if not complete:
            _cleanup_failed_scenario(tmp_path)
            process.join(0.5)
        if process.is_alive():
            process.kill()
            process.join(2)
        process.close()
