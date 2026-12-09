# Copyright 2026 The RPent Authors.
# Licensed under the Apache License, Version 2.0.
"""Opt-in per-World inherited stream monitor. Other Kit log sinks are out of scope."""

import datetime
import json
import os
from pathlib import Path
import queue
import re
import selectors
import secrets
import struct
import socket
import sys
import tempfile
import threading
import time
from contextlib import contextmanager, suppress

_CHUNK = 65536
_MAX_LINE = 1048576
_QUEUE_CHUNKS = 256
_QUEUE_WAIT_SECONDS = 0.2
_DEFAULT_MAX_BYTES = 256 * 1024 * 1024
_MIN_ROLLING_BYTES = 4 * 4096  # Two segments per stream.
# Longer than the largest accepted timestamp/elapsed/severity/channel header.
# Retaining this overlap detects a header split by a fence without rescanning
# the whole earlier unterminated line on every RPC.
_KIT_HEADER_OVERLAP = 1024
_KIT_RECORD = re.compile(
    rb'[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}'
    rb'(?:\.[0-9]{1,9})?Z \[[0-9][0-9,]{0,31}ms\] '
    rb'\[(Verbose|Info|Warning|Error|Fatal)\] \[[^\]\r\n]{1,512}\]'
)
_KIT_ERROR_PREFIX = re.compile(
    rb'[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}'
    rb'(?:\.[0-9]{1,9})?Z \[[0-9][0-9,]{0,31}ms\] '
    rb'\[(Error|Fatal)\] \['
)


def kit_severity(line):
    """Find tested Kit timestamp/elapsed/severity/channel records within a byte line.

    A prior progress message may lack a newline. Unknown text stays unknown.
    A quoted or fabricated record with the exact same framing is indistinguishable
    from a genuine Kit record in stdout/stderr and can conservatively fail closed.
    """
    found = None
    # A recognized Error/Fatal prefix is sufficient; otherwise a very long
    # or partially written channel could make a known error appear unknown at
    # a fence. Like complete records, quoted prefixes can be false positives.
    error = _KIT_ERROR_PREFIX.search(line)
    if error:
        return error.group(1).decode('ascii')
    # All variable-length fields are bounded, making each candidate's work
    # bounded even for adversarial native progress output with many 'Z ['s.
    for match in _KIT_RECORD.finditer(line):
        level = match.group(1).decode('ascii')
        if level in ('Error', 'Fatal'):
            return level
        found = level
    return found


def log_gate_config(config):
    value = config.get('shared_world_log_monitor', False)
    if value is False:
        return None
    allowed = {'directory', 'fence_timeout_s', 'max_bytes', 'graceful_teardown_s', 'retention', 'ignored_error_substrings'}
    if not isinstance(value, dict) or set(value) - allowed or 'directory' not in value:
        raise ValueError('shared_world_log_monitor must contain directory and optional fence_timeout_s/max_bytes/graceful_teardown_s/retention/ignored_error_substrings')
    path = value['directory']
    if not isinstance(path, str) or not path or not os.path.isabs(path):
        raise ValueError('shared_world_log_monitor.directory must be an absolute directory')
    timeout = value.get('fence_timeout_s', 5.0)
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not 0 < timeout <= 300:
        raise ValueError('shared_world_log_monitor.fence_timeout_s must be in (0, 300]')
    limit = value.get('max_bytes', _DEFAULT_MAX_BYTES)
    if type(limit) is not int or not 0 < limit <= 2**40:
        raise ValueError('shared_world_log_monitor.max_bytes must be an integer in (0, 2**40]')
    retention = value.get('retention', 'full')
    _validate_retention(retention, limit)
    graceful = value.get('graceful_teardown_s', 5.0)
    if isinstance(graceful, bool) or not isinstance(graceful, (int, float)) or not 0 < graceful <= 15:
        raise ValueError('shared_world_log_monitor.graceful_teardown_s must be in (0, 15]')
    ignored_raw = value.get('ignored_error_substrings', ())
    if isinstance(ignored_raw, (str, bytes)) or not isinstance(ignored_raw, (list, tuple)):
        raise ValueError('shared_world_log_monitor.ignored_error_substrings must be a list or tuple of nonempty strings')
    ignored = []
    for item in ignored_raw:
        if not isinstance(item, str) or not item.strip():
            raise ValueError('shared_world_log_monitor.ignored_error_substrings entries must be nonempty strings')
        ignored.append(item)
    return {'directory': path, 'fence_timeout_s': float(timeout), 'max_bytes': limit,
            'graceful_teardown_s': float(graceful), 'retention': retention,
            'ignored_error_substrings': tuple(ignored),
            'world_save_dir': str(config.get('save_dir', ''))}


def _validate_retention(retention, limit):
    if retention not in ('full', 'rolling'):
        raise ValueError('shared_world_log_monitor.retention must be full or rolling')
    if retention == 'rolling' and limit < _MIN_ROLLING_BYTES:
        raise ValueError(f'shared_world_log_monitor.max_bytes must be at least {_MIN_ROLLING_BYTES} for rolling retention')


def _write_all(f, data, stored, stream):
    view = memoryview(data)
    while view:
        written = f.write(view)
        if not written:
            raise OSError('zero-length log write')
        stored[stream] += written
        view = view[written:]


class _RollingStream:
    """Single-writer, bounded chronological tail of one inherited stream."""

    def __init__(self, directory, name, segment_bytes):
        self.path = directory / f'{name}.tail.current'
        self.previous = directory / f'{name}.tail.previous'
        self.file = self.path.open('xb', buffering=0)
        self.segment_bytes = segment_bytes
        self.current_bytes = 0
        self.previous_bytes = 0
        self.evicted_bytes = 0

    def write(self, data):
        if self.current_bytes == self.segment_bytes:
            self.file.close()
            os.replace(self.path, self.previous)
            self.evicted_bytes += self.previous_bytes
            self.previous_bytes = self.current_bytes
            self.current_bytes = 0
            self.file = self.path.open('xb', buffering=0)
        written = self.file.write(data[:self.segment_bytes - self.current_bytes])
        self.current_bytes += written
        return written

    def close(self):
        self.file.close()

    def receipt(self):
        return {'start_offset': self.evicted_bytes,
                'end_offset': self.evicted_bytes + self.previous_bytes + self.current_bytes,
                'previous_bytes': self.previous_bytes, 'current_bytes': self.current_bytes}


class WorldLogGate:
    """One supervisor only: nonblocking readers + bounded asynchronous disk writer."""

    def __init__(self, directory, world_save_dir="", max_bytes=_DEFAULT_MAX_BYTES, retention="full",
                 ignored_error_substrings=()):
        _validate_retention(retention, max_bytes)
        # Filesystem operations must not stall the supervisor indefinitely.
        created, errors = [], []
        def create_directory():
            try:
                created.append(Path(tempfile.mkdtemp(prefix='world-', dir=directory)))
            except BaseException as exc:
                errors.append(exc)
        directory_thread = threading.Thread(target=create_directory, daemon=True)
        directory_thread.start()
        directory_thread.join(timeout=5)
        if directory_thread.is_alive():
            raise TimeoutError('World log directory creation timed out')
        if errors:
            raise OSError(f'World log directory creation failed: {errors[0]}')
        self.directory = created[0]
        self._events = queue.Queue(maxsize=_QUEUE_CHUNKS)
        self._queue_waits = 0
        self._queue_wait_seconds = 0.0
        self._queue_max_wait = 0.0
        self._fault_in, self._fault_out = socket.socketpair()
        self._fence_parent, self.fence_child = socket.socketpair()
        self.fence_token = secrets.token_hex(16).encode('ascii')
        self._fence_prefix = b'\x00RLG:' + self.fence_token + b':'
        self._fence_length = len(self._fence_prefix) + 16 + 1
        self._fences = {}
        self._fault_out.setblocking(False)
        self._lock = threading.Lock()
        self.failure = None
        self.closed_streams = set()
        self.retention = retention
        self._rolling_logs = {}
        self._first_queue_gap = {}
        self.max_bytes = max_bytes
        self.started_monotonic = time.monotonic()
        self.counts = {'stdout': 0, 'stderr': 0}
        self.observed = {'stdout': 0, 'stderr': 0}
        self.discarded = {'stdout': 0, 'stderr': 0}
        self.stored = {'stdout': 0, 'stderr': 0}
        self.live_pid = None
        self.live_start_ticks = None
        self.supervisor_cleanup_failure = None
        self.graceful_teardown = {'attempted': False}
        self.world_save_dir = world_save_dir
        self.unknown_lines = {'stdout': 0, 'stderr': 0}
        self.unterminated_lines = {'stdout': 0, 'stderr': 0}
        self.severity_counts = {'Verbose': 0, 'Info': 0, 'Warning': 0, 'Error': 0, 'Fatal': 0}
        self._ignored_errors = tuple((s, s.encode('utf-8')) for s in ignored_error_substrings)
        self.ignored_error_counts = {s: 0 for s, _ in self._ignored_errors}
        self.line_classification_complete = True
        self.stream_integrity_complete = True
        self._pipes = {name: os.pipe() for name in ('stdout', 'stderr')}
        self._reader = threading.Thread(target=self._read, daemon=True, name='world-log-reader')
        self._writer = threading.Thread(target=self._write, daemon=True, name='world-log-writer')
        self._writer.start()
        self._reader.start()

    @property
    def signal(self):
        return self._fault_in

    @property
    def fence_signal(self):
        return self._fence_parent

    def close_child_fence(self):
        self.fence_child.close()

    def consume_fence_failure(self):
        with suppress(BlockingIOError, OSError):
            self._fence_parent.setblocking(False)
            return self._fence_parent.recv(128)
        return b''

    def _notify(self):
        with suppress(BlockingIOError, OSError):
            self._fault_out.send(b'!')

    def _set_failure(self, detail, *, integrity_failure):
        with self._lock:
            if integrity_failure:
                self.stream_integrity_complete = False
            if self.failure is None:
                self.failure = detail
        self._notify()

    def _fail(self, detail):
        self._set_failure(detail, integrity_failure=True)

    def _kit_fail(self, detail):
        self._set_failure(detail, integrity_failure=False)

    def _record_line(self, name, line):
        # Count each recognizable severity prefix without retaining message
        # bodies or an unbounded event list. A line can contain multiple Kit
        # records after an unterminated progress message.
        found = False
        excerpt = None
        for match in _KIT_ERROR_PREFIX.finditer(line):
            found = True
            level = match.group(1).decode('ascii')
            self.severity_counts[level] += 1
            if level == 'Error' and self._ignored_errors:
                matched_ignore = next((label for label, needle in self._ignored_errors if needle in line), None)
                if matched_ignore is not None:
                    self.ignored_error_counts[matched_ignore] += 1
                    continue
            if excerpt is None:
                excerpt = line[:2048].decode('utf-8', errors='replace').strip()[:512]
            self._kit_fail(f'Kit {level} on {name}: {excerpt}')
        for match in _KIT_RECORD.finditer(line):
            level = match.group(1).decode('ascii')
            if level not in ('Error', 'Fatal'):
                found = True
                self.severity_counts[level] += 1
        if not found:
            self.unknown_lines[name] += 1

    def _enqueue(self, item):
        """Give a stalled writer one bounded wait before marking a stream gap."""
        try:
            self._events.put_nowait(item)
        except queue.Full:
            if self.failure is not None:
                raise
            started = time.monotonic()
            self._queue_waits += 1
            try:
                self._events.put(item, timeout=_QUEUE_WAIT_SECONDS)
            finally:
                elapsed = time.monotonic() - started
                self._queue_wait_seconds += elapsed
                self._queue_max_wait = max(self._queue_max_wait, elapsed)

    def _read(self):
        selector = selectors.DefaultSelector()
        buffers = {}
        fence_scan_start = {}
        try:
            for name, (readfd, _) in self._pipes.items():
                os.set_blocking(readfd, False)
                selector.register(readfd, selectors.EVENT_READ, name)
                buffers[name] = bytearray()
                fence_scan_start[name] = 0
            while selector.get_map():
                for key, _ in selector.select(.1):
                    name = key.data
                    try:
                        data = os.read(key.fd, _CHUNK)
                    except BlockingIOError:
                        continue
                    except OSError as exc:
                        self._fail(f'{name} stream read failed: {exc}')
                        data = b''
                    if not data:
                        if buffers[name]:
                            self.unterminated_lines[name] += 1
                            line = bytes(buffers[name])
                            self._record_line(name, line)
                        selector.unregister(key.fd)
                        os.close(key.fd)
                        with self._lock:
                            self.closed_streams.add(name)
                        self._notify()
                        continue
                    self.observed[name] += len(data)
                    accepted = data
                    if self.retention == 'full':
                        remaining = max(0, self.max_bytes - sum(self.counts.values()))
                        accepted = data[:remaining]
                    dropped = len(data) - len(accepted)
                    self.counts[name] += len(accepted)
                    self.discarded[name] += dropped
                    if accepted:
                        try:
                            self._enqueue((name, accepted))
                        except queue.Full:
                            self._first_queue_gap.setdefault(name, self.observed[name] - len(data))
                            self._fail('log writer queue overflow; stream evidence incomplete')
                    if dropped:
                        self._fail(f'World log byte limit exceeded: max_bytes={self.max_bytes}; '
                                   'subsequent bytes were discarded while stopping')
                    buf = buffers[name]
                    buf.extend(accepted)
                    while True:
                        marker = buf.find(self._fence_prefix)
                        newline = buf.find(b'\n')
                        if marker >= 0 and (newline < 0 or marker < newline):
                            # A long unterminated line and its fence may arrive
                            # in the same read. Fail before queueing either ACK.
                            if marker > _MAX_LINE:
                                self._fail(f'{name} log line exceeded {_MAX_LINE} bytes')
                            if len(buf) < marker + self._fence_length:
                                break
                            # Kit may write a complete severity/channel prefix
                            # without a newline. Do not acknowledge it as safe.
                            pending_line = bytes(buf[fence_scan_start[name]:marker])
                            pending_level = kit_severity(pending_line)
                            if pending_level in ('Error', 'Fatal'):
                                self._kit_fail(f'Kit {pending_level} on {name}: '
                                               f'{pending_line.decode("utf-8", errors="replace").strip()[:512]}')
                            raw = bytes(buf[marker + len(self._fence_prefix):marker + self._fence_length - 1])
                            if buf[marker + self._fence_length - 1] != 0:
                                self._fail('malformed log fence marker')
                                break
                            try:
                                sequence = int(raw, 16)
                            except ValueError:
                                self._fail('malformed log fence sequence')
                                break
                            fence_scan_start[name] = max(0, marker - _KIT_HEADER_OVERLAP)
                            del buf[marker:marker + self._fence_length]
                            seen = self._fences.setdefault(sequence, set())
                            if name in seen:
                                self._fail('duplicate log fence marker')
                            seen.add(name)
                            if len(seen) == 2:
                                try:
                                    self._enqueue(('fence', sequence))
                                except queue.Full:
                                    self._fail('log writer queue overflow while fencing')
                                del self._fences[sequence]
                            continue
                        if newline < 0:
                            break
                        if newline > _MAX_LINE:
                            self._fail(f'{name} log line exceeded {_MAX_LINE} bytes')
                        line = bytes(buf[:newline + 1])
                        del buf[:newline + 1]
                        fence_scan_start[name] = max(0, fence_scan_start[name] - newline - 1)
                        self._record_line(name, line)
                    # An incomplete gate marker is not application line data.
                    partial_marker = buf.find(self._fence_prefix)
                    line_bytes = (partial_marker if partial_marker >= 0 and
                                  len(buf) < partial_marker + self._fence_length else len(buf))
                    if partial_marker < 0 and line_bytes > _MAX_LINE:
                        # The marker prefix itself can be split across reads.
                        for size in range(min(len(self._fence_prefix) - 1, len(buf)), 0, -1):
                            if buf[-size:] == self._fence_prefix[:size]:
                                line_bytes -= size
                                break
                    if line_bytes > _MAX_LINE:
                        self._fail(f'{name} log line exceeded {_MAX_LINE} bytes')
                        self.line_classification_complete = False
                        buf.clear()
                        fence_scan_start[name] = 0
        except BaseException as exc:
            self._fail(f'log reader failed: {type(exc).__name__}: {exc}')
        finally:
            selector.close()

    def _write(self):
        files = {}
        try:
            for name in ('stdout', 'stderr'):
                if self.retention == 'rolling':
                    files[name] = self._rolling_logs[name] = _RollingStream(
                        self.directory, name, self.max_bytes // 4
                    )
                else:
                    files[name] = (self.directory / f'{name}.log').open('xb', buffering=0)
            while True:
                item = self._events.get()
                if item is None:
                    break
                name, data = item
                if name == 'fence':
                    if self.failure is None:
                        try:
                            self._fence_parent.sendall(struct.pack('!Q', data))
                        except OSError:
                            if self.failure is None:
                                raise
                    continue
                _write_all(files[name], data, self.stored, name)
        except BaseException as exc:
            self._fail(f'log writer failed: {type(exc).__name__}: {exc}')
        finally:
            for f in files.values():
                try:
                    f.close()
                except OSError as exc:
                    self._fail(f'log file close failed: {exc}')
            for stream, count in self.counts.items():
                if self.stored[stream] != count:
                    self._fail(f'{stream} log byte count mismatch')

    def _receipt(self):
        elapsed = max(0.0, time.monotonic() - self.started_monotonic)
        retention = {'retention': self.retention}
        if self.retention == 'rolling':
            tails = (None if self._writer.is_alive() else
                     {name: stream.receipt() for name, stream in self._rolling_logs.items()})
            if tails:
                # Once a chunk fails to enter the writer queue, stored-file positions
                # on this stream can no longer identify the original pipe offsets.
                for name, offset in self._first_queue_gap.copy().items():
                    if name in tails:
                        tails[name].update(start_offset=None, end_offset=None,
                                           first_queue_gap_offset=offset)
            retention['retained_ranges'] = tails
            retention['full_raw_history_available'] = (
                tails is not None and len(tails) == 2 and self.stream_integrity_complete
                and not self._reader.is_alive() and self.observed == self.stored
                and all(tail['start_offset'] == 0 for tail in tails.values())
            )
        return {**retention, 'live_pid': self.live_pid, 'live_start_ticks': self.live_start_ticks,
                'elapsed_s': elapsed, 'observed_bytes_per_s': (sum(self.observed.values()) / elapsed if elapsed else None),
                'writer_queue': {'max_chunks': self._events.maxsize, 'waits': self._queue_waits,
                                 'total_wait_s': self._queue_wait_seconds, 'longest_wait_s': self._queue_max_wait,
                                 'wait_limit_s': _QUEUE_WAIT_SECONDS},
                'fence_token': self.fence_token.decode('ascii'),
                'supervisor_pid': os.getpid(), 'world_save_dir': self.world_save_dir,
                'max_bytes': self.max_bytes, 'observed': dict(self.observed),
                'discarded': dict(self.discarded), 'counts': dict(self.counts),
                'stored': dict(self.stored), 'unknown_lines': dict(self.unknown_lines),
                'unterminated_lines': dict(self.unterminated_lines),
                'severity_counts': dict(self.severity_counts),
                'ignored_error_counts': dict(self.ignored_error_counts),
                'failure': self.failure,
                'line_classification_complete': self.line_classification_complete,
                'stream_integrity_complete': self.stream_integrity_complete,
                'supervisor_cleanup_failure': self.supervisor_cleanup_failure,
                'graceful_teardown': dict(self.graceful_teardown),
                'closed_streams': sorted(self.closed_streams),
                'reader_alive': self._reader.is_alive(), 'writer_alive': self._writer.is_alive(),
                'time_utc8': datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(),
                'scope': 'bounded finalization snapshot; inherited stdout/stderr only; unknown formats and other sinks excluded'}

    def severity_summary(self):
        """Bounded recognized totals, including the first/primary Kit event."""
        reasons = []
        if self._reader.is_alive(): reasons.append('reader_active')
        if self._writer.is_alive(): reasons.append('writer_active')
        if not self.line_classification_complete: reasons.append('line_classification_truncated')
        if not self.stream_integrity_complete: reasons.append('stream_integrity_failure')
        if self.counts != self.stored: reasons.append('storage_mismatch')
        if any(self.discarded.values()): reasons.append('bytes_discarded')
        return {'error': self.severity_counts['Error'], 'fatal': self.severity_counts['Fatal'],
                'complete': not reasons, 'incomplete_reasons': reasons,
                'scope': 'recognized inherited stdout/stderr records only; includes primary'}

    def _persist_receipt(self):
        # Called on a daemon thread: a stalled network filesystem must not
        # hold the owner forever. os.replace makes a completed receipt atomic.
        fd, name = tempfile.mkstemp(prefix='.monitor-', suffix='.tmp', dir=self.directory)
        try:
            with os.fdopen(fd, 'w', encoding='utf-8') as file:
                json.dump(self._receipt(), file, indent=2)
                file.write('\n')
            os.replace(name, self.directory / 'monitor.json')
        except BaseException:
            with suppress(OSError):
                os.unlink(name)
            raise

    @contextmanager
    def redirect_spawn(self):
        """Called only in the dedicated supervisor, before starting any live worker."""
        # The tracker otherwise starts inside live.start() and inherits the
        # temporary stdout/stderr pipes. This narrows, but cannot eliminate,
        # a concurrent tracker-death/restart race; missing EOF fails closed.
        from multiprocessing import resource_tracker
        resource_tracker.ensure_running()
        saved = []
        try:
            for stream, fd in (('stdout', 1), ('stderr', 2)):
                saved.append((fd, os.dup(fd)))
                os.dup2(self._pipes[stream][1], fd)
                os.close(self._pipes[stream][1])
            yield
        finally:
            for fd, original in saved:
                os.dup2(original, fd)
                os.close(original)

    def consume_signal(self):
        with suppress(BlockingIOError, OSError):
            self._fault_in.setblocking(False)
            while self._fault_in.recv(4096):
                pass

    def interrupt_fence(self):
        """Wake a worker waiting on a fence after a recorded gate failure."""
        with suppress(OSError):
            self._fence_parent.shutdown(socket.SHUT_RDWR)

    def finish(self, live_pid, live_start_ticks=None, supervisor_cleanup_failure=None):
        """Called after reaping live World. Do not block indefinitely on disk or EOF."""
        self._reader.join(timeout=1)
        if self._reader.is_alive():
            self._fail('log streams did not reach EOF after World exit')
        self.live_pid = live_pid
        self.live_start_ticks = live_start_ticks
        self.supervisor_cleanup_failure = supervisor_cleanup_failure
        try:
            self._events.put(None, timeout=.2)
        except queue.Full:
            self._fail('log writer queue did not drain')
        self._writer.join(timeout=1)
        if self._writer.is_alive():
            self._fail('log writer did not stop')
        for stream, count in self.counts.items():
            if self.stored[stream] != count:
                self._fail(f'{stream} log byte count mismatch')
        receipt_errors = []
        def persist_receipt():
            try:
                self._persist_receipt()
            except BaseException as exc:
                receipt_errors.append(exc)
        receipt_thread = threading.Thread(target=persist_receipt, daemon=True)
        receipt_thread.start()
        receipt_thread.join(timeout=1)
        if receipt_thread.is_alive():
            self._fail('log receipt write did not finish within deadline')
        elif receipt_errors:
            self._fail(f'log receipt write failed: {type(receipt_errors[0]).__name__}: {receipt_errors[0]}')
        self._fault_in.close()
        self._fault_out.close()
        self._fence_parent.close()
        self.fence_child.close()
        return self.failure
