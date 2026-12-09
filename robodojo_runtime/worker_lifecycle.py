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

"""Bounded IPC and Linux process ownership for a shared RoboDojo world."""

import ctypes
import logging
import math
import multiprocessing
import os
import platform
import signal
import socket
import struct
import sys
import threading
import time
from collections.abc import Mapping
from contextlib import contextmanager, suppress
from multiprocessing.connection import wait
from multiprocessing.reduction import ForkingPickler
from multiprocessing.util import Finalize

from robodojo_runtime.failure import failure_category, record_failure
from robodojo_runtime.world_log_gate import WorldLogGate, log_gate_config

_DEFAULT_TIMEOUTS = {"startup": 600, "call": 120, "reset": 900, "candidate": 600, "candidate_close": 30, "close": 15}
_TERMINATE_GRACE = 2
_KILL_GRACE = 3
_SUPERVISOR_GRACE = _TERMINATE_GRACE + _KILL_GRACE + 2
_FRAME_SIZE = struct.Struct("!Q")
_COLD_CAPTURE_DEADLINE = "cold_capture_deadline"
logger = logging.getLogger(__name__)


def _add_exception_note(error, note):
    if hasattr(error, "add_note"):
        error.add_note(note)
    else:  # Python 3.10 can retain notes on the exception without replacing it.
        error.__dict__.setdefault("__notes__", []).append(note)


class KitLogGateError(RuntimeError):
    """Inherited World log stream reported an error or became unreliable."""


def _gate_severity(detail):
    if detail and detail.startswith('RoboDojo log gate: Kit Error on '):
        return 'error'
    if detail and detail.startswith('RoboDojo log gate: Kit Fatal on '):
        return 'fatal'
    return 'unknown'


class _ColdCaptureTimeout(TimeoutError):
    """The resident worker did not finish its first zero-delay capture on time."""


class _InitializationTimeout(TimeoutError):
    """The shared World's total initialization budget expired."""


def initialization_timeout(config):
    value = config.get("shared_world_initialization_timeout_s")
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError("shared_world_initialization_timeout_s must be positive finite seconds or None")
    return float(value)


def camera_timeout(config):
    value = config.get("shared_world_camera_timeout_s", 30)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError("shared_world_camera_timeout_s must be positive finite seconds")
    return float(value)


def shared_timeouts(config):
    overrides = config.get("shared_world_timeouts", {})
    if not isinstance(overrides, Mapping) or set(overrides) - _DEFAULT_TIMEOUTS.keys():
        raise ValueError("shared_world_timeouts accepts startup, call, reset, candidate, candidate_close and close")
    timeouts = dict(_DEFAULT_TIMEOUTS)
    for name, value in overrides.items():
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value <= 0
        ):
            raise ValueError(f"shared_world_timeouts.{name} must be positive finite seconds")
        timeouts[name] = value
    if "shared_world_camera_timeout_s" in config:
        camera = camera_timeout(config)
        if "call" not in overrides:
            timeouts["call"] = max(timeouts["call"], camera + 30)
        elif timeouts["call"] <= camera:
            raise ValueError("shared_world_timeouts.call must exceed shared_world_camera_timeout_s")
    return timeouts


def _remaining(deadline):
    return max(0, deadline - time.monotonic())


def _wait_supervisor_exit(process, timeout):
    """Wait for a child to become waitable, rather than for pipe EOF.

    On Linux a multiprocessing sentinel pipe can reach EOF while the child
    is still completing exit; a following waitpid(WNOHANG) can then return 0.
    A pidfd only becomes readable after the task reaches an exited state.
    """
    if process.exitcode is not None:
        return True
    try:
        pidfd = open_pidfd(process.pid)
    except ProcessLookupError:
        # Another multiprocessing cleanup may already have reaped the child.
        if process.exitcode is not None:
            return True
        raise
    try:
        return bool(wait([pidfd], timeout=timeout))
    finally:
        os.close(pidfd)


class FramedSocket:
    """Use one deadline for every blocking operation in a pickled exchange."""

    def __init__(self, sock):
        self.socket = sock

    def _set_timeout(self, deadline):
        timeout = None if deadline is None else _remaining(deadline)
        if timeout == 0:
            raise TimeoutError
        self.socket.settimeout(timeout)

    def send(self, value, deadline=None):
        payload = ForkingPickler.dumps(value)
        self._set_timeout(deadline)
        self.socket.sendall(_FRAME_SIZE.pack(len(payload)))
        self._set_timeout(deadline)
        self.socket.sendall(payload)

    def _read(self, view, deadline):
        while view:
            self._set_timeout(deadline)
            size = self.socket.recv_into(view)
            if not size:
                raise EOFError
            view = view[size:]

    def recv(self, deadline=None):
        header = bytearray(_FRAME_SIZE.size)
        self._read(memoryview(header), deadline)
        (size,) = _FRAME_SIZE.unpack(header)
        payload = bytearray(size)
        self._read(memoryview(payload), deadline)
        return ForkingPickler.loads(payload)

    @contextmanager
    def watch_cold_capture(self, deadline):
        """Let the owning process enforce the deadline even inside a blocked Kit call."""
        self.send((_COLD_CAPTURE_DEADLINE, deadline), deadline)
        try:
            yield
        finally:
            self.send((_COLD_CAPTURE_DEADLINE, None), deadline)

    def close(self):
        self.socket.close()


class _FencedFramedSocket(FramedSocket):
    """Fence bytes already written to both inherited pipes before an RPC reply.

    Native stdio and asynchronous Kit logs not yet written to those pipes are
    outside this fence; a later detected error still invalidates the World.
    """
    def __init__(self, sock, fence_sock, token, timeout):
        super().__init__(sock)
        self._fence_sock = fence_sock
        self._token = token
        self._timeout = timeout
        self._sequence = 0
        self._broken = False

    def startup_rpc_closed(self):
        """Inspect the startup RPC endpoint without reading data or changing its timeout."""
        import select

        poller = select.poll()
        hangup = select.POLLRDHUP | select.POLLHUP
        poller.register(self.socket, hangup)
        events = poller.poll(0)
        if events and events[0][1] & (select.POLLERR | select.POLLNVAL):
            raise OSError("Could not inspect RoboDojo startup RPC endpoint")
        return bool(events and events[0][1] & hangup)

    def recv(self, deadline=None):
        value = super().recv(deadline)
        if isinstance(value, tuple) and value and value[0] == 'close':
            # Tell the supervisor before the worker starts normal close cleanup.
            self._fence_sock.sendall(b'C')
        return value

    def send(self, value, deadline=None):
        if isinstance(value, tuple) and len(value) >= 2 and isinstance(value[0], bool):
            if self._broken:
                raise EOFError('World log fence is broken')
            try:
                self._sequence += 1
                marker = b'\x00RLG:' + self._token + b':' + f'{self._sequence:016x}'.encode() + b'\x00'
                sys.stdout.flush()
                sys.stderr.flush()
                for fd in (1, 2):
                    if os.write(fd, marker) != len(marker):
                        raise OSError('short World log fence write')
                self._fence_sock.settimeout(self._timeout)
                ack = bytearray()
                while len(ack) < 8:
                    chunk = self._fence_sock.recv(8 - len(ack))
                    if not chunk:
                        raise EOFError('World log fence acknowledgement closed')
                    ack.extend(chunk)
                if struct.unpack('!Q', ack)[0] != self._sequence:
                    raise ValueError('World log fence sequence mismatch')
            except BaseException:
                self._broken = True
                with suppress(OSError):
                    self._fence_sock.send(b'!')
                raise
        return super().send(value, deadline)

    def close(self):
        try:
            self._fence_sock.close()
        finally:
            super().close()


def _set_subreaper():
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(36, 1, 0, 0, 0) != 0:  # PR_SET_CHILD_SUBREAPER
        errno = ctypes.get_errno()
        raise OSError(errno, os.strerror(errno))


def _guard_parent_death(expected_parent):
    """Die if the spawning parent exits, including before prctl registration.

    PR_SET_PDEATHSIG is cleared across fork, so each owned process must arm
    its own guard. The expected PID is captured before spawn; checking only
    getppid() here would miss a parent that died during Python startup.
    """
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(1, signal.SIGKILL, 0, 0, 0) != 0:  # PR_SET_PDEATHSIG
        errno = ctypes.get_errno()
        raise OSError(errno, os.strerror(errno))
    if os.getppid() != expected_parent:
        os._exit(1)


def _pidfd_syscall(number, *args):
    # Python builds with older headers can omit the wrappers. The two shared
    # GPU binding architectures use the same Linux pidfd syscall numbers.
    if platform.system() != "Linux" or platform.machine() not in {"x86_64", "aarch64"}:
        raise RuntimeError("RoboDojo shared workers require Linux pidfd support")
    libc = ctypes.CDLL(None, use_errno=True)
    libc.syscall.restype = ctypes.c_long
    result = libc.syscall(number, *args)
    if result < 0:
        errno = ctypes.get_errno()
        raise OSError(errno, os.strerror(errno))
    return result


def open_pidfd(pid):
    if hasattr(os, "pidfd_open"):
        return os.pidfd_open(pid)
    return _pidfd_syscall(434, pid, 0)


def _signal_pidfd(pidfd, sig):
    with suppress(ProcessLookupError):
        if hasattr(signal, "pidfd_send_signal"):
            signal.pidfd_send_signal(pidfd, sig)
        else:
            _pidfd_syscall(424, pidfd, sig, None, 0)


def _start_live(gate, sock, worker, n_envs, parent_pid, fence_sock=None, fence_token=None,
                fence_timeout=None, initialization_deadline=None):
    with gate, sock:
        _guard_parent_death(parent_pid)
        os.setsid()
        gate.sendall(b"R")
        # The supervisor must know it owns the session before any native
        # initialization or descendant launch. EOF cancels this launch.
        if gate.recv(1) != b"S":
            return
        gate.close()
        channel = (_FencedFramedSocket(sock, fence_sock, fence_token, fence_timeout)
                   if fence_sock is not None else FramedSocket(sock))
        try:
            config = channel.recv()
        except EOFError:
            return
        if initialization_deadline is None or time.monotonic() < initialization_deadline:
            worker(channel, config, n_envs)


def _reap(process, pidfd, deadline):
    if not wait([pidfd], timeout=_remaining(deadline)):
        raise TimeoutError(f"Could not reap RoboDojo process {process.pid} after SIGKILL")
    exitcode = process.exitcode  # Reap the direct child through multiprocessing.
    process.join(0)
    process.close()
    return exitcode


def _reap_gated_process(process):
    process.join(_KILL_GRACE)
    exitcode = process.exitcode
    if exitcode is None:
        raise TimeoutError(f"Could not reap gated RoboDojo process {process.pid}")
    process.close()
    return exitcode


def _signal_group(pgid, sig):
    try:
        os.killpg(pgid, sig)
    except ProcessLookupError:
        pass


def _append_cleanup_error(current, stage, detail):
    """Keep each bounded cleanup cause without replacing earlier failures."""
    entry = f'{stage}: {str(detail)[:256]}'
    return f'{current}; {entry}' if current else entry


def _owned_tracker_identity():
    """Only identify a tracker actually created by this supervisor process."""
    from multiprocessing import resource_tracker
    tracker = resource_tracker._resource_tracker
    with tracker._lock:
        if tracker._pid is None:
            return None  # Inherited tracker belongs to another process.
        pid, fd = tracker._pid, tracker._fd
        with open(f'/proc/{pid}/stat', encoding='utf-8') as stream:
            fields = stream.read().rsplit(')', 1)[1].split()
        if int(fields[1]) != os.getpid():
            raise RuntimeError('resource tracker is not owned by this supervisor')
        return pid, int(fields[19]), fd


def _detach_owned_tracker(identity):
    """Drop only our writer fd; pidfd allows bounded cleanup without PID reuse."""
    if identity is None:
        return None
    from multiprocessing import resource_tracker
    tracker = resource_tracker._resource_tracker
    pid, start, fd = identity
    with tracker._lock:
        if tracker._pid != pid or tracker._fd != fd:
            raise RuntimeError('resource tracker ownership changed')
        pidfd = open_pidfd(pid)
        try:
            with open(f'/proc/{pid}/stat', encoding='utf-8') as stream:
                fields = stream.read().rsplit(')', 1)[1].split()
            if int(fields[1]) != os.getpid() or int(fields[19]) != start:
                raise RuntimeError('resource tracker process identity changed')
            os.close(fd)
            tracker._fd = None
            tracker._pid = None
            return pidfd
        except BaseException:
            os.close(pidfd)
            raise


def _finish_owned_tracker(identity, pidfd):
    if pidfd is None:
        return
    pid = identity[0]
    try:
        if not wait([pidfd], timeout=.25):
            _signal_pidfd(pidfd, signal.SIGKILL)
            if not wait([pidfd], timeout=_KILL_GRACE):
                raise TimeoutError('owned resource tracker did not exit after SIGKILL')
            raise TimeoutError('owned resource tracker required SIGKILL during cleanup')
    finally:
        with suppress(ChildProcessError):
            os.waitpid(pid, os.WNOHANG)
        os.close(pidfd)


def _reap_live_tree(process, pidfd, owns_group, abort):
    if owns_group:
        # No Process polling, joining or child launch precedes these signals.
        # The unreaped session leader pins this PGID even if it already died.
        if abort and not wait([pidfd], timeout=0):
            _signal_group(process.pid, signal.SIGTERM)
            wait([pidfd], timeout=_TERMINATE_GRACE)
        _signal_group(process.pid, signal.SIGKILL)
    else:
        _signal_pidfd(pidfd, signal.SIGKILL)
    deadline = time.monotonic() + _KILL_GRACE
    exitcode = _reap(process, pidfd, deadline)
    # Only the dedicated subreaper runs this wait. Its sole child created the
    # session so any remaining children are adopted from that live worker.
    while True:
        try:
            pid, _ = os.waitpid(-1, os.WNOHANG)
        except ChildProcessError:
            return exitcode
        if not pid:
            remaining = _remaining(deadline)
            if not remaining:
                raise TimeoutError("Could not reap RoboDojo shared worker descendants")
            time.sleep(min(0.01, remaining))


def _supervise(control, sock, worker, n_envs, log_config=None, initialization_deadline=None):
    process = pidfd = owner_pidfd = log_gate = None
    fault_sock = None
    tracker_identity = tracker_pidfd = None
    owns_group = False
    abort = True
    exitcode = error = live_pid = live_start_ticks = cleanup_error = gate_severity_summary = None
    with control, sock:
        try:
            owner_pid = multiprocessing.parent_process().pid
            if os.getppid() != owner_pid:
                return
            owner_pidfd = open_pidfd(owner_pid)
            if os.getppid() != owner_pid:
                return
            # Stay available to reap if the caller's own group is shut down.
            os.setsid()
            _set_subreaper()
            # Keep the session leader waitable even if the caller ignores SIGCHLD.
            signal.signal(signal.SIGCHLD, signal.SIG_DFL)
            context = multiprocessing.get_context("spawn")
            gate, child_gate = socket.socketpair()
            with gate, child_gate:
                if initialization_deadline is not None and time.monotonic() >= initialization_deadline:
                    return
                if log_config is not None:
                    log_gate = WorldLogGate(
                        log_config['directory'], log_config['world_save_dir'],
                        log_config['max_bytes'], log_config['retention'],
                        ignored_error_substrings=log_config.get('ignored_error_substrings', ()),
                    )
                    from multiprocessing import resource_tracker
                    resource_tracker.ensure_running()
                    tracker_identity = _owned_tracker_identity()
                live = context.Process(
                    target=_start_live,
                    args=(child_gate, sock, worker, n_envs, os.getpid(),
                          log_gate.fence_child if log_gate else None,
                          log_gate.fence_token if log_gate else None,
                          log_config['fence_timeout_s'] if log_gate else None, initialization_deadline),
                )
                try:
                    if initialization_deadline is not None and time.monotonic() >= initialization_deadline:
                        return
                    if log_config is None:
                        live.start()
                    else:
                        # Redirect before starting the child so Python spawn
                        # output is captured, in this dedicated supervisor only.
                        previous = os.environ.get('PYTHONUNBUFFERED')
                        try:
                            os.environ['PYTHONUNBUFFERED'] = '1'
                            with log_gate.redirect_spawn():
                                if initialization_deadline is not None and time.monotonic() >= initialization_deadline:
                                    return
                                live.start()
                        finally:
                            if previous is None:
                                os.environ.pop('PYTHONUNBUFFERED', None)
                            else:
                                os.environ['PYTHONUNBUFFERED'] = previous
                finally:
                    # A patched or interrupted start can raise after launching
                    # a child. Retain it for the same bounded cleanup path.
                    if live.pid is not None:
                        process = live
                        live_pid = live.pid
                if log_gate is not None:
                    # spawn may replace a tracker that died after the precheck.
                    tracker_identity = _owned_tracker_identity()
                live_pid = process.pid
                if log_gate is not None:
                    with open(f'/proc/{live_pid}/stat', encoding='utf-8') as stat:
                        live_start_ticks = int(stat.read().rsplit(')', 1)[1].split()[19])
                    log_gate.close_child_fence()
                child_gate.close()
                if log_gate is not None:
                    # Dedicated supervisor copy, used only to invalidate the
                    # worker RPC on a gate fault. Closed promptly on all paths.
                    fault_sock = sock.dup()
                sock.close()
                pidfd = open_pidfd(process.pid)
                cancellation = {control, owner_pidfd}
                watch = [*cancellation, pidfd]
                if log_gate is not None:
                    watch.extend((log_gate.signal, log_gate.fence_signal))
                ready = wait([*watch, gate])
                if gate in ready and cancellation.isdisjoint(ready) and (log_gate is None or not log_gate.failure) and gate.recv(1) == b"R":
                    owns_group = True
                    gate.sendall(b"S")
                    close_started = False
                    while True:
                        ready = wait(watch)
                        if log_gate is not None and log_gate.signal in ready:
                            if log_gate.failure:
                                error = f"RoboDojo log gate: {log_gate.failure}"
                                abort = True
                                break
                            # A close notification can race the pipe EOF event.
                            if log_gate.fence_signal in watch:
                                ready.extend(x for x in wait([log_gate.fence_signal], timeout=.25) if x not in ready)
                        if log_gate is not None and log_gate.fence_signal in ready:
                            commands = log_gate.consume_fence_failure()
                            if commands:
                                if any(byte not in (ord('C'), ord('!')) for byte in commands) or b'!' in commands:
                                    if not log_gate.failure:
                                        log_gate._fail("log fence acknowledgement failed or timed out")
                                    error = f"RoboDojo log gate: {log_gate.failure}"
                                    abort = True
                                    break
                                if b'C' in commands:
                                    close_started = True
                            else:
                                # A clean worker closes this channel before its pidfd is readable.
                                watch.remove(log_gate.fence_signal)
                        if log_gate is not None and log_gate.signal in ready:
                            log_gate.consume_signal()
                            if log_gate.failure:
                                error = f"RoboDojo log gate: {log_gate.failure}"
                                abort = True
                                break
                            if log_gate.closed_streams and not close_started and not wait([pidfd], timeout=.25):
                                log_gate._fail("inherited log stream closed while World is alive")
                                error = f"RoboDojo log gate: {log_gate.failure}"
                                abort = True
                                break
                        if not set(ready).intersection(cancellation | {pidfd}):
                            continue
                        abort = not cancellation.isdisjoint(ready)
                        break
                elif log_gate is not None and log_gate.failure:
                    error = f"RoboDojo log gate: {log_gate.failure}"
        except Exception as failure:
            if log_gate is not None and process is None:
                log_gate._fail(f"setup failed: {type(failure).__name__}: {failure}")
            error = (f"RoboDojo log gate: setup failed: {failure}" if log_config is not None and process is None
                     else f"RoboDojo shared worker supervisor failed: {failure}")
        finally:
            sock.close()
            if owner_pidfd is not None:
                os.close(owner_pidfd)
            if (log_gate is not None and log_gate.failure and fault_sock is not None
                    and process is not None and pidfd is not None and owns_group):
                # Do not send a concurrent framed response. Once shutdown is
                # applied it prevents later writes and wakes idle recv; a
                # response already delivered, or sent after a prior fence ACK
                # while the supervisor was not scheduled, cannot be revoked.
                # A broken fence also wakes send so _worker can enter close.
                with suppress(OSError):
                    fault_sock.shutdown(socket.SHUT_RDWR)
                log_gate.interrupt_fence()
                budget = log_config['graceful_teardown_s']
                exited = bool(wait([pidfd], timeout=budget))
                log_gate.graceful_teardown = {'attempted': True, 'timeout_s': budget,
                                              'outcome': 'exited' if exited else 'timeout'}
                if exited:
                    abort = False
                else:
                    abort = True
                    cleanup_error = _append_cleanup_error(cleanup_error, 'gate graceful teardown',
                                                          f'timed out after {budget}s')
            if fault_sock is not None:
                fault_sock.close()
            if log_gate is not None:
                try:
                    # Also discover a tracker created during a failed spawn.
                    tracker_identity = _owned_tracker_identity()
                    tracker_pidfd = _detach_owned_tracker(tracker_identity)
                except Exception as failure:
                    cleanup_error = _append_cleanup_error(cleanup_error, 'owned resource tracker detach failed', failure)
            if process is not None:
                try:
                    if pidfd is None:  # Native startup is still gated.
                        process.kill()
                        exitcode = _reap_gated_process(process)
                    else:
                        exitcode = _reap_live_tree(process, pidfd, owns_group, abort)
                    if (log_gate is not None and log_gate.graceful_teardown.get('outcome') == 'exited'
                            and exitcode):
                        cleanup_error = _append_cleanup_error(cleanup_error, 'gate graceful teardown',
                                                              f'exited with code {exitcode}')
                except Exception as failure:
                    cleanup_error = _append_cleanup_error(cleanup_error, 'worker process reap failed', failure)
                finally:
                    if pidfd is not None:
                        os.close(pidfd)
            if tracker_pidfd is not None:
                try:
                    _finish_owned_tracker(tracker_identity, tracker_pidfd)
                except Exception as failure:
                    cleanup_error = _append_cleanup_error(cleanup_error, 'owned resource tracker reap failed', failure)
            if log_gate is not None:
                try:
                    gate_error = log_gate.finish(live_pid, live_start_ticks, cleanup_error)
                    gate_severity_summary = log_gate.severity_summary()
                    if gate_error:
                        error = f"RoboDojo log gate: {gate_error}"
                except Exception as failure:
                    cleanup_error = _append_cleanup_error(cleanup_error, 'monitor cleanup failed', failure)
                    error = error or f"RoboDojo log gate: monitor cleanup failed: {failure}"
            try:
                FramedSocket(control).send((exitcode, error, cleanup_error, gate_severity_summary), time.monotonic() + 1)
            except (EOFError, OSError):
                pass  # The caller may have exited before the tree was reaped.


def finish_candidate(process, pidfd, *, received, close_timeout, status=None):
    """Reap the disposable process before accepting its snapshot or reporting failure."""
    if pidfd is None:  # Startup input has yet to reach the candidate.
        return _reap_gated_process(process), False
    try:
        forced = False
        start = time.monotonic()
        if not wait([pidfd], timeout=close_timeout if received else 0):
            forced = True
            if received:
                logger.warning(
                    "Terminating RoboDojo reset candidate %s after Kit close timeout: status=%s elapsed=%.3fs limit=%.3fs",
                    process.pid, status, time.monotonic() - start, close_timeout,
                )
            _signal_pidfd(pidfd, signal.SIGTERM)
            if not wait([pidfd], timeout=_TERMINATE_GRACE):
                _signal_pidfd(pidfd, signal.SIGKILL)
        pid = process.pid
        exitcode = _reap(process, pidfd, time.monotonic() + _KILL_GRACE)
        logger.info("RoboDojo reset candidate %s reaped: status=%s exit=%s forced=%s elapsed=%.3fs",
                    pid, status, exitcode, forced, time.monotonic() - start)
        return exitcode, forced
    finally:
        os.close(pidfd)


def _close_owner_sockets(control, rpc):
    # Finalize runs before multiprocessing waits for non-daemon children.
    for sock in (control, rpc):
        with suppress(OSError):
            sock.shutdown(socket.SHUT_WR)
        sock.close()


class SharedWorker:
    """Own a shared world's RPC lifecycle and its dedicated process supervisor."""

    def __init__(self, worker, config, n_envs, *, initialization_deadline=None):
        self._startup_retry = config.get("shared_world_startup_retry") is True
        self._initialization_started = time.monotonic()
        self._initialization_timeout = initialization_timeout(config)
        self._initialization_deadline = (None if self._initialization_timeout is None else
                                         self._initialization_started + self._initialization_timeout)
        if initialization_deadline is not None:
            self._initialization_deadline = initialization_deadline
            self._initialization_started = initialization_deadline - self._initialization_timeout
        self._timeouts = shared_timeouts(config)
        self._log_config = log_gate_config(config)
        self._log_failure = None
        self._gate_severity_summary = None
        self._pass_deadline = "shared_world_camera_timeout_s" in config
        self._camera_timeout = camera_timeout(config) if self._pass_deadline else None
        self._state = threading.Lock()
        self._done = threading.Event()
        self._busy = self._closed = False
        self._cleanup_failure = None
        self._first_observation_pending = True
        caller, live = socket.socketpair()
        control, supervisor = socket.socketpair()
        self._rpc = FramedSocket(caller)
        self._control = control
        self._process = multiprocessing.get_context("spawn").Process(
            target=_supervise, args=(supervisor, live, worker, n_envs, self._log_config, initialization_deadline)
        )
        deadline, init_limited = self._operation_deadline("startup")
        self._initialization_progress("startup", "begin")
        with live, supervisor:
            try:
                if initialization_deadline is not None and time.monotonic() >= initialization_deadline:
                    expired = self._initialization_error("startup")
                    record_failure(expired, phase="startup", category="initialization_timeout",
                                   state_invalid=True, cleanup_status="completed")
                    raise expired
                self._process.start()
            except BaseException:
                caller.close()
                control.close()
                raise
        self._finalizer = Finalize(self, _close_owner_sockets, (control, caller), exitpriority=10)
        worker_reported_error = False
        try:
            self._rpc.send(config, deadline)
            ok, result = self._rpc.recv(deadline)
            if not ok:
                worker_reported_error = True
                raise RuntimeError(result)
        except BaseException as error:
            cleaned = self._abort(error)
            if self._log_failure and not worker_reported_error:
                result = KitLogGateError(self._log_failure)
            elif isinstance(error, TimeoutError) and init_limited:
                result = self._initialization_error("startup")
            elif isinstance(error, TimeoutError):
                result = TimeoutError("Timed out starting the RoboDojo shared world")
            elif isinstance(error, (EOFError, OSError)):
                result = RuntimeError("RoboDojo shared worker exited during startup")
            else:
                result = error
            self._note_initialization_limits(result)
            category = ("kit_log_gate" if self._log_failure and not worker_reported_error else
                        "initialization_timeout" if isinstance(result, _InitializationTimeout) else failure_category(error))
            status = "completed" if cleaned else "failed"
            record_failure(result, phase="startup", category=category, state_invalid=True,
                           cleanup_status=status,
                           kit_severity=_gate_severity(self._log_failure) if category == "kit_log_gate" else "unknown")
            if category == "kit_log_gate" and isinstance(error, TimeoutError):
                result.robodojo_failure["secondary_failures"] = [{
                    "phase": "startup", "category": "initialization_timeout" if init_limited else "timeout",
                    "cleanup_status": status,
                }]
            if self._log_failure and worker_reported_error:
                result.robodojo_failure["secondary_kit_events"] = [{
                    "category": "kit_log_gate", "world_index": None, "phase": "startup",
                    "kit_severity": _gate_severity(self._log_failure), "cleanup_status": status,
                }]
            if self._log_failure or (self._startup_retry and isinstance(result, TimeoutError)):
                self._attach_gate_severity_summary(result)
            if result is not error:
                raise result from error
            raise
        self._initialization_progress("startup", "end")

    def _deadline(self, name):
        return time.monotonic() + self._timeouts[name]

    def _attach_gate_severity_summary(self, error):
        """Expose bounded recognized counts and later same-World severities."""
        summary = getattr(self, '_gate_severity_summary', None)
        if not isinstance(summary, dict) or not isinstance(getattr(error, 'robodojo_failure', None), dict):
            return
        counts = {name: value if type(value := summary.get(name)) is int and value >= 0 else 0
                  for name in ('error', 'fatal')}
        allowed_reasons = {'reader_active', 'writer_active', 'line_classification_truncated',
                           'stream_integrity_failure', 'storage_mismatch', 'bytes_discarded'}
        reasons = [reason for reason in summary.get('incomplete_reasons', ()) if reason in allowed_reasons]
        error.robodojo_failure['recognized_kit_severity_counts'] = {
            **counts, 'complete': summary.get('complete') is True and not reasons,
            'incomplete_reasons': reasons,
            'scope': 'recognized inherited streams only; counts include first gate event'}
        primary = _gate_severity(self._log_failure)
        events = error.robodojo_failure.setdefault('secondary_kit_events', [])
        for severity, count in counts.items():
            later = max(0, count - (1 if severity == primary else 0))
            if later:
                events.append({'category': 'kit_log_gate', 'world_index': None, 'phase': 'cleanup',
                               'kit_severity': severity, 'count': later,
                               'cleanup_status': error.robodojo_failure.get('cleanup_status', 'unknown')})
        if not events:
            del error.robodojo_failure['secondary_kit_events']

    def _operation_deadline(self, name):
        phase_deadline = self._deadline(name)
        total = self._initialization_deadline
        if total is not None and self._first_observation_pending and total <= phase_deadline:
            return total, True
        return phase_deadline, False

    def _initialization_progress(self, phase, event):
        if self._initialization_deadline is not None and self._first_observation_pending:
            elapsed = time.monotonic() - self._initialization_started
            logger.info("RoboDojo initialization phase=%s event=%s elapsed_s=%.3f budget_s=%.3f remaining_s=%.3f",
                        phase, event, elapsed, self._initialization_timeout,
                        max(0.0, self._initialization_deadline - time.monotonic()))

    def _initialization_error(self, phase):
        elapsed = time.monotonic() - self._initialization_started
        return _InitializationTimeout(
            f"RoboDojo shared world initialization timed out during {phase} "
            f"(elapsed {elapsed:.3f}s; total budget {self._initialization_timeout:.3f}s); "
            "existing phase and camera limits remain independent"
        )

    def _note_initialization_limits(self, error):
        if self._initialization_deadline is not None and self._first_observation_pending:
            _add_exception_note(
                error,
                f"The {self._initialization_timeout:.3f}s initialization budget is an additional "
                "upper limit; existing phase and camera timeouts can expire earlier."
            )

    def _request(self, method, args, deadline, init_limited=False):
        pass_deadline = self._pass_deadline or (self._initialization_deadline is not None and self._first_observation_pending)
        request = ((method, args, deadline, True) if init_limited else
                   (method, args, deadline) if pass_deadline else (method, args))
        self._rpc.send(request, deadline)
        reply = self._rpc.recv(deadline)
        while reply[0] == _COLD_CAPTURE_DEADLINE:
            capture_deadline = min(deadline, reply[1])
            try:
                ended = self._rpc.recv(capture_deadline)
            except TimeoutError as error:
                if init_limited and reply[1] == deadline:
                    raise self._initialization_error("first_observation") from error
                raise _ColdCaptureTimeout(
                    f"RoboDojo cold zero_delay camera capture exceeded its deadline during {method}"
                ) from error
            if ended != (_COLD_CAPTURE_DEADLINE, None):
                raise RuntimeError("Missing end of RoboDojo cold camera capture")
            reply = self._rpc.recv(deadline)
        return reply

    def call(self, method, *args):
        with self._state:
            if self._closed:
                raise RuntimeError("RoboDojo shared world is closed or needs to be recreated")
            if self._busy:
                raise RuntimeError("A RoboDojo shared world call is already in progress")
            self._busy = True
        phase = ("first_observation" if method == "get_obs" and self._first_observation_pending else
                 "observation" if method == "get_obs" else method)
        self._initialization_progress(phase, "begin")
        init_limited = False
        try:
            deadline, init_limited = self._operation_deadline("reset" if method == "reset" else "call")
            reply = self._request(method, args, deadline, init_limited)
            ok, result = reply[:2]
        except BaseException as error:
            with self._state:
                closing = self._closed
                self._closed = True
            cleaned = self._abort(error) if not closing else False
            if closing:
                self._raise_closed_during_call(phase, error)
            if self._log_failure:
                result = KitLogGateError(self._log_failure)
                self._note_initialization_limits(result)
                status = "completed" if cleaned else "failed"
                record_failure(result, phase=phase, category="kit_log_gate", state_invalid=True,
                               cleanup_status=status, kit_severity=_gate_severity(self._log_failure))
                self._attach_gate_severity_summary(result)
                if isinstance(error, TimeoutError):
                    category = ("cold_capture_timeout" if isinstance(error, _ColdCaptureTimeout) else
                                "initialization_timeout" if init_limited else "timeout")
                    result.robodojo_failure["secondary_failures"] = [{
                        "phase": phase, "category": category, "cleanup_status": status,
                    }]
                raise result from error
            initialization_expired = (
                isinstance(error, _InitializationTimeout) or
                (isinstance(error, TimeoutError) and not isinstance(error, _ColdCaptureTimeout) and init_limited)
            )
            if initialization_expired:
                result = error if isinstance(error, _InitializationTimeout) else self._initialization_error(phase)
                record_failure(result, phase=phase, category="initialization_timeout", state_invalid=True,
                               cleanup_status="completed" if cleaned else "failed")
                if result is not error:
                    raise result from error
                raise
            if isinstance(error, _ColdCaptureTimeout):
                self._note_initialization_limits(error)
                record_failure(error, phase=phase, category="cold_capture_timeout", state_invalid=True,
                               cleanup_status="completed" if cleaned else "failed")
                if self._startup_retry:
                    self._attach_gate_severity_summary(error)
                raise
            if isinstance(error, TimeoutError):
                detail = (f" (RPC budget {self._timeouts['reset' if method == 'reset' else 'call']}s; "
                          f"per-frame camera budget {self._camera_timeout}s)") if self._pass_deadline else ""
                result = TimeoutError(f"Timed out in RoboDojo shared world {method}{detail}")
            elif isinstance(error, (EOFError, OSError)):
                result = RuntimeError(f"RoboDojo shared worker exited during {method}")
            else:
                result = error
            self._note_initialization_limits(result)
            record_failure(result, phase=phase, category=failure_category(error), state_invalid=True,
                           cleanup_status="completed" if cleaned else "failed")
            if self._startup_retry and isinstance(result, TimeoutError):
                self._attach_gate_severity_summary(result)
            if result is not error:
                raise result from error
            raise
        else:
            # Decide whether the owner is closed before allowing another caller
            # to observe _busy=False.  No RPC may enter after a failed step.
            safe_reset = (method == "reset" and len(reply) == 3 and
                          reply[2] == {"version": 1, "reset_safety": "audited_candidate_precommit"})
            invalid = not ok and not safe_reset
            with self._state:
                closing = self._closed
                if not closing:
                    if invalid:
                        self._closed = True
                    if ok:
                        self._initialization_progress(phase, "end")
                    if ok and method in ("get_obs", "step"):
                        self._first_observation_pending = False
                    self._busy = False
            if closing:
                self._raise_closed_during_call(phase)
            if not ok:
                error = RuntimeError(result)
                if invalid:
                    # The worker has returned an error, so its main thread is
                    # responsive. Give it a bounded opportunity to release its
                    # cameras before resorting to process-group termination.
                    cleaned = self._close_after_worker_failure(error)
                    status = "completed" if cleaned else "failed"
                else:
                    status = "not_attempted"
                record_failure(error, phase=phase, category="worker_error", state_invalid=invalid,
                               cleanup_status=status)
                if getattr(self, "_log_failure", None):
                    # Preserve the completed worker failure as primary; a Kit
                    # event observed while it was closing is additional evidence.
                    error.robodojo_failure["secondary_kit_events"] = [{
                        "category": "kit_log_gate", "world_index": None, "phase": "close",
                        "kit_severity": _gate_severity(self._log_failure), "cleanup_status": status,
                    }]
                    self._attach_gate_severity_summary(error)
                raise error
            return result

    def _raise_closed_during_call(self, phase, cause=None):
        done = self._done.wait(2 * self._timeouts["close"] + _SUPERVISOR_GRACE +
                               self._gate_supervisor_extra())
        if self._log_failure:
            result = KitLogGateError(self._log_failure)
            record_failure(result, phase=phase, category="kit_log_gate", state_invalid=True,
                           cleanup_status=("unknown" if not done else
                                           "failed" if self._cleanup_failure else "completed"),
                           kit_severity=_gate_severity(self._log_failure))
            self._attach_gate_severity_summary(result)
            raise result from cause
        raise RuntimeError("RoboDojo shared world was closed during the call") from cause

    def close(self, clear_cache):
        with self._state:
            closing = self._closed
            self._closed = True
            busy = self._busy
        if closing:
            if not self._done.wait(2 * self._timeouts["close"] + _SUPERVISOR_GRACE +
                                   self._gate_supervisor_extra()):
                raise TimeoutError("Timed out waiting for RoboDojo shared world cleanup")
            if self._cleanup_failure is not None:
                raise RuntimeError("RoboDojo shared world cleanup previously failed") from self._cleanup_failure
            return
        if busy:
            try:
                self._shutdown(force=True)
            except BaseException as cause:
                if self._log_failure:
                    error = KitLogGateError(self._log_failure)
                    record_failure(error, phase="close", category="kit_log_gate", state_invalid=True,
                                   cleanup_status="failed", kit_severity=_gate_severity(self._log_failure))
                    self._attach_gate_severity_summary(error)
                    raise error from cause
                raise
            if self._log_failure:
                error = KitLogGateError(self._log_failure)
                record_failure(error, phase="close", category="kit_log_gate", state_invalid=True,
                               cleanup_status="completed", kit_severity=_gate_severity(self._log_failure))
                self._attach_gate_severity_summary(error)
                raise error
            return
        try:
            ok, result = self._request("close", (clear_cache,), self._deadline("close"))
            if not ok:
                raise RuntimeError(result)
            if not _wait_supervisor_exit(self._process, self._timeouts["close"]):
                raise TimeoutError("RoboDojo shared worker did not exit after close acknowledgement")
        except BaseException as error:
            cleaned = self._abort(error)
            if self._log_failure:
                result = KitLogGateError(self._log_failure)
                record_failure(result, phase="close", category="kit_log_gate", state_invalid=True,
                               cleanup_status="completed" if cleaned else "failed",
                               kit_severity=_gate_severity(self._log_failure))
                self._attach_gate_severity_summary(result)
                raise result from error
            if isinstance(error, TimeoutError):
                raise TimeoutError("Timed out closing the RoboDojo shared world") from error
            if isinstance(error, (EOFError, OSError)):
                raise RuntimeError("RoboDojo shared worker exited before acknowledging close") from error
            raise
        try:
            self._shutdown(force=False)
        except BaseException as cause:
            if self._log_failure:
                error = KitLogGateError(self._log_failure)
                record_failure(error, phase="close", category="kit_log_gate", state_invalid=True,
                               cleanup_status="failed", kit_severity=_gate_severity(self._log_failure))
                self._attach_gate_severity_summary(error)
                raise error from cause
            raise
        if self._log_failure:
            error = KitLogGateError(self._log_failure)
            record_failure(error, phase="close", category="kit_log_gate", state_invalid=True,
                           cleanup_status="completed", kit_severity=_gate_severity(self._log_failure))
            self._attach_gate_severity_summary(error)
            raise error

    def _abort(self, original_error):
        try:
            self._shutdown(force=True)
        except Exception as cleanup_error:
            self._cleanup_failure = cleanup_error
            _add_exception_note(original_error, str(cleanup_error))
            return False
        return True

    def _close_after_worker_failure(self, original_error):
        """Try one bounded orderly close after a completed failure reply.

        Do not call this for RPC timeout/disconnect: the worker may still be
        executing a partial action. The original exception remains authoritative.
        """
        deadline = self._deadline("close")
        try:
            ok, result = self._request("close", (False,), deadline)
            if not ok:
                raise RuntimeError(result)
            if not _wait_supervisor_exit(self._process, _remaining(deadline)):
                raise TimeoutError("Timed out waiting for the failed World to close")
            self._shutdown(force=False)
            return True
        except BaseException as cleanup_error:
            _add_exception_note(original_error, f"Orderly close after worker failure failed: {cleanup_error}")
            # _shutdown always sets _done and closes its control socket, even
            # if it fails; a second shutdown would obscure that failure.
            cleaned = self._abort(original_error) if not self._done.is_set() else False
            if not isinstance(cleanup_error, Exception):
                raise
            return cleaned

    def _gate_supervisor_extra(self):
        config = getattr(self, '_log_config', None)
        return 0 if config is None else 8 + config['graceful_teardown_s']

    def _shutdown(self, *, force):
        try:
            with self._control:
                if force:
                    # Wake the supervisor and any thread blocked on this RPC.
                    with suppress(OSError):
                        self._control.shutdown(socket.SHUT_WR)
                    with suppress(OSError):
                        self._rpc.socket.shutdown(socket.SHUT_RDWR)
                grace = _SUPERVISOR_GRACE + self._gate_supervisor_extra()
                if force and not _wait_supervisor_exit(self._process, grace):
                    raise TimeoutError("Timed out reaping the RoboDojo shared worker supervisor")
                self._process.join(0)
                if self._process.exitcode is None:
                    raise TimeoutError("Timed out reaping the RoboDojo shared worker supervisor")
                supervisor_exit = self._process.exitcode
                self._process.close()
                if supervisor_exit:
                    raise RuntimeError(f"RoboDojo shared worker supervisor exited with code {supervisor_exit}")
                status = FramedSocket(self._control)
                supervisor_status = status.recv(time.monotonic() + 1)
                exitcode, error = supervisor_status[:2]
                cleanup_error = supervisor_status[2] if len(supervisor_status) > 2 else None
                self._gate_severity_summary = supervisor_status[3] if len(supervisor_status) > 3 else None
                if error and error.startswith("RoboDojo log gate:"):
                    self._log_failure = error
                elif error:
                    raise RuntimeError(error)
                if cleanup_error:
                    raise RuntimeError(f"RoboDojo worker cleanup failed: {cleanup_error}")
                if not force and exitcode and not self._log_failure:
                    raise RuntimeError(f"RoboDojo shared worker exited with code {exitcode}")
        except BaseException as error:
            # Publish failure before signalling completion to concurrent close().
            self._cleanup_failure = error
            raise
        finally:
            try:
                self._finalizer.cancel()
                self._rpc.close()
            except BaseException as error:
                if self._cleanup_failure is None:
                    self._cleanup_failure = error
                raise
            finally:
                self._done.set()
