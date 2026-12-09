"""CPU fault tests for the optional per-World stream gate."""
import json
import os
from pathlib import Path
import time

import pytest

from robodojo_runtime.worker_lifecycle import KitLogGateError, SharedWorker
from robodojo_runtime.world_log_gate import kit_severity, log_gate_config


def log_worker(channel, config, n_envs):
    try:
        return _log_worker_body(channel, config, n_envs)
    except (EOFError, OSError, ValueError):
        # Expected when the supervisor rejects a response after a gate fault.
        return


def _log_worker_body(channel, config, n_envs):
    mode = config.get('test_mode')
    if mode == 'ignore_term':
        import signal
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
    if mode == 'startup_error':
        os.write(2, b'2026-12-05T00:00:00Z [2ms] [Error] [omni.start] boot failure\n')
        time.sleep(.05)
    if mode == 'startup_hang':
        time.sleep(8)
    if mode == 'startup_worker_failure':
        channel.send((False, 'original startup failure'))
        return
    channel.send((True, None))
    while True:
        request = channel.recv()
        method = request[0]
        if method == 'step' and mode == 'worker_error_close_gate':
            channel.send((False, 'original worker failure', {'version': 1, 'reset_safety': 'unknown'}))
            continue
        if method == 'close' and mode == 'worker_error_close_gate':
            channel.send((True, None))
            os.write(2, b'2026-12-05T00:00:00Z [3ms] [Error] [omni.close] secondary error\n')
            time.sleep(.2)
            return
        if method == 'step' and mode in ('step_error', 'ignore_term'):
            os.write(2, b'2026-12-05T00:00:00Z [3ms] [Error] [omni.test] injected step error\n')
            time.sleep(30 if mode == 'ignore_term' else .05)
        if method == 'step' and mode == 'step_error_immediate':
            os.write(2, b'2026-12-05T00:00:00Z [3ms] [Error] [omni.test] immediate error\n')
        if method == 'arm_async_error':
            import threading
            def emit_later():
                time.sleep(.1)
                os.write(2, b'2026-12-05T00:00:00Z [4ms] [Error] [omni.test] later error\n')
            threading.Thread(target=emit_later, daemon=True).start()
        if method == 'warning':
            os.write(1, b'2026-12-05T00:00:00Z [4ms] [Warning] [omni.physx] example warning\n')
        if method == 'close' and mode == 'slow_close':
            channel.send((True, None))
            os.close(1)
            time.sleep(1)
            return
        if method == 'close' and mode == 'close_error':
            channel.send((True, None))
            os.write(2, b'2026-12-05T00:00:00Z [3ms] [Error] [omni.close] close failure\n')
            time.sleep(.2)
            return
        if method == 'hang':
            time.sleep(20)
        if method == 'limit':
            os.write(1, b'x' * 16384)
            time.sleep(.05)
        if method == 'early_eof':
            os.close(1)
            time.sleep(.5)
        channel.send((True, method))
        if method == 'close':
            return


def cfg(root, mode=None):
    return {'shared_world_log_monitor': {'directory': str(root)}, 'test_mode': mode,
            'shared_world_timeouts': {'startup': 10, 'call': 10, 'close': 3}}


def graceful_gate_worker(channel, config, n_envs):
    """CPU stand-in: a cooperative finally represents native.close()."""
    import threading
    try:
        channel.send((True, None))
        while True:
            request = channel.recv()
            method = request[0]
            if method == 'step':
                os.write(2, b'2026-12-05T00:00:00Z [3ms] [Error] [test] graceful fault\n')
                if config.get('test_hang'):
                    time.sleep(30)
                else:
                    time.sleep(.05)
            if method == 'arm_idle_error':
                def emit():
                    time.sleep(.1)
                    os.write(2, b'2026-12-05T00:00:00Z [4ms] [Error] [test] idle fault\n')
                threading.Thread(target=emit, daemon=True).start()
            channel.send((True, method))
            if method == 'close':
                return
    except (EOFError, OSError):
        pass
    finally:
        if config.get('cleanup_fatal'):
            os.write(2, b'2026-12-05T00:00:00Z [4ms] [Error] [test] later '
                        b'2026-12-05T00:00:00Z [5ms] [Fatal] [test] cleanup\n')
        Path(config['cleanup_marker']).write_text('cleanup ran')


def test_gate_fault_allows_bounded_cooperative_cleanup(tmp_path):
    config = cfg(tmp_path)
    config['cleanup_marker'] = str(tmp_path / 'cleanup')
    config['shared_world_log_monitor']['graceful_teardown_s'] = 2
    worker = SharedWorker(graceful_gate_worker, config, 1)
    with pytest.raises(KitLogGateError, match='graceful fault') as caught:
        worker.call('step')
    assert caught.value.robodojo_failure['cleanup_status'] == 'completed'
    assert caught.value.robodojo_failure['kit_severity'] == 'error'
    assert Path(config['cleanup_marker']).read_text() == 'cleanup ran'
    receipt = json.loads(next(tmp_path.glob('world-*/monitor.json')).read_text())
    assert receipt['graceful_teardown']['outcome'] == 'exited'
    assert receipt['counts'] == receipt['stored']
    worker.close(False)


def test_gate_error_then_cleanup_error_and_fatal_reach_owner(tmp_path):
    config = cfg(tmp_path)
    config.update(cleanup_marker=str(tmp_path / 'cleanup'), cleanup_fatal=True)
    config['shared_world_log_monitor']['graceful_teardown_s'] = 2
    worker = SharedWorker(graceful_gate_worker, config, 1)
    with pytest.raises(KitLogGateError, match='graceful fault') as caught:
        worker.call('step')
    info = caught.value.robodojo_failure
    assert info['kit_severity'] == 'error'
    assert info['recognized_kit_severity_counts']['error'] == 2
    assert info['recognized_kit_severity_counts']['fatal'] == 1
    assert info['recognized_kit_severity_counts']['complete'] is True
    assert [(event['kit_severity'], event['count']) for event in info['secondary_kit_events']] == [
        ('error', 1), ('fatal', 1)]
    assert all(event['world_index'] is None for event in info['secondary_kit_events'])
    receipt = json.loads(next(tmp_path.glob('world-*/monitor.json')).read_text())
    assert receipt['severity_counts']['Error'] == 2
    assert receipt['severity_counts']['Fatal'] == 1
    worker.close(False)
    try:
        import ray.cloudpickle as cloudpickle
    except ImportError:
        return  # The 3.11 CPU environment does not have Ray installed.
    assert cloudpickle.loads(cloudpickle.dumps(caught.value)).robodojo_failure == info


def test_group_attributes_same_world_secondary_severity_counts():
    import threading
    from concurrent.futures import Future
    from robodojo_runtime.bridge import _SharedWorldGroup
    from robodojo_runtime.failure import record_failure
    primary = record_failure(KitLogGateError('primary'), phase='step', category='kit_log_gate',
                             state_invalid=True, cleanup_status='completed', kit_severity='error')
    primary.robodojo_failure['recognized_kit_severity_counts'] = {
        'error': 1, 'fatal': 1, 'complete': True, 'scope': 'recognized only'}
    primary.robodojo_failure['secondary_kit_events'] = [
        {'category': 'kit_log_gate', 'world_index': None, 'phase': 'cleanup',
         'kit_severity': 'fatal', 'count': 1, 'cleanup_status': 'completed'}]
    future = Future()
    future.set_exception(primary)
    _SharedWorldGroup._collect_parallel_kit_events(primary, 2, [(2, future)])
    group = _SharedWorldGroup.__new__(_SharedWorldGroup)
    group.worlds = []
    group._close_lock = threading.Lock()
    group._failure_cleanup_error = None
    group._record_group_failure(primary, 'step')
    assert primary.robodojo_failure['recognized_kit_severity_counts']['world_index'] == 2
    assert primary.robodojo_failure['secondary_kit_events'][0]['world_index'] == 2


def test_gate_fault_hung_worker_forces_cleanup_and_retains_primary(tmp_path):
    config = cfg(tmp_path)
    config.update(cleanup_marker=str(tmp_path / 'cleanup'), test_hang=True)
    config['shared_world_log_monitor']['graceful_teardown_s'] = .25
    worker = SharedWorker(graceful_gate_worker, config, 1)
    start = time.monotonic()
    with pytest.raises(KitLogGateError, match='graceful fault') as caught:
        worker.call('step')
    assert time.monotonic() - start < 8
    assert caught.value.robodojo_failure['cleanup_status'] == 'failed'
    assert caught.value.robodojo_failure['kit_severity'] == 'error'
    assert not Path(config['cleanup_marker']).exists()
    receipt = json.loads(next(tmp_path.glob('world-*/monitor.json')).read_text())
    assert receipt['graceful_teardown']['outcome'] == 'timeout'
    assert 'timed out' in receipt['supervisor_cleanup_failure']
    with pytest.raises(RuntimeError, match='cleanup previously failed'):
        worker.close(False)


def _supervisor_with_injected_tracker_failure(*args):
    import robodojo_runtime.worker_lifecycle as lifecycle
    def fail(_identity):
        raise RuntimeError('injected tracker detach failure')
    lifecycle._detach_owned_tracker = fail
    lifecycle._supervise(*args)


def test_gate_timeout_and_tracker_failure_both_reach_receipt_and_cause(tmp_path, monkeypatch):
    import robodojo_runtime.worker_lifecycle as lifecycle
    monkeypatch.setattr(lifecycle, '_supervise', _supervisor_with_injected_tracker_failure)
    config = cfg(tmp_path)
    config.update(cleanup_marker=str(tmp_path / 'cleanup'), test_hang=True)
    config['shared_world_log_monitor']['graceful_teardown_s'] = .25
    worker = SharedWorker(graceful_gate_worker, config, 1)
    with pytest.raises(KitLogGateError, match='graceful fault') as caught:
        worker.call('step')
    assert caught.value.robodojo_failure['cleanup_status'] == 'failed'
    receipt = json.loads(next(tmp_path.glob('world-*/monitor.json')).read_text())
    assert receipt['graceful_teardown']['outcome'] == 'timeout'
    cleanup = receipt['supervisor_cleanup_failure']
    assert 'gate graceful teardown: timed out' in cleanup
    assert 'owned resource tracker detach failed: injected tracker detach failure' in cleanup
    notes = getattr(caught.value.__cause__, '__notes__', ())
    assert any('gate graceful teardown: timed out' in note and
               'owned resource tracker detach failed' in note for note in notes)


def test_gate_fault_while_idle_wakes_worker_for_cleanup(tmp_path):
    config = cfg(tmp_path)
    config['cleanup_marker'] = str(tmp_path / 'cleanup')
    config['shared_world_log_monitor']['graceful_teardown_s'] = 2
    worker = SharedWorker(graceful_gate_worker, config, 1)
    assert worker.call('arm_idle_error') == 'arm_idle_error'
    deadline = time.monotonic() + 5
    while not Path(config['cleanup_marker']).exists() and time.monotonic() < deadline:
        time.sleep(.01)
    assert Path(config['cleanup_marker']).read_text() == 'cleanup ran'
    with pytest.raises(KitLogGateError, match='idle fault'):
        worker.call('step')
    worker.close(False)


def test_gate_fault_concurrent_owner_close_keeps_primary_and_deadline(tmp_path):
    import threading
    config = cfg(tmp_path)
    config.update(cleanup_marker=str(tmp_path / 'cleanup'), test_hang=True)
    config['shared_world_log_monitor']['graceful_teardown_s'] = .5
    worker = SharedWorker(graceful_gate_worker, config, 1)
    failures = []
    def step():
        try:
            worker.call('step')
        except BaseException as error:
            failures.append(error)
    thread = threading.Thread(target=step)
    thread.start()
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        logs = list(tmp_path.glob('world-*/stderr.log'))
        if logs and b'graceful fault' in logs[0].read_bytes():
            break
        time.sleep(.01)
    else:
        raise AssertionError('test Error was not written')
    start = time.monotonic()
    try:
        worker.close(False)
    except BaseException as error:
        failures.append(error)
    thread.join(timeout=8)
    assert not thread.is_alive()
    assert time.monotonic() - start < 8
    assert any(isinstance(error, KitLogGateError) and
               error.robodojo_failure['kit_severity'] == 'error' and
               error.robodojo_failure['cleanup_status'] == 'failed' for error in failures)


def test_config_rejects_unknown_and_bad_directory(tmp_path):
    assert log_gate_config({}) is None
    assert log_gate_config({'shared_world_log_monitor': {'directory': str(tmp_path)}})
    for value in (True, {}, {'directory': 'relative'}, {'directory': str(tmp_path), 'extra': 1}):
        with pytest.raises(ValueError):
            log_gate_config({'shared_world_log_monitor': value})


def test_startup_error_reaches_owner_and_world_is_reaped(tmp_path):
    start = time.monotonic()
    with pytest.raises(KitLogGateError, match='boot failure') as info:
        SharedWorker(log_worker, cfg(tmp_path, 'startup_error'), 2)
    assert time.monotonic() - start < 6
    assert info.value.robodojo_failure['category'] == 'kit_log_gate'
    assert info.value.robodojo_failure['cleanup_status'] == 'completed'
    logs = list(tmp_path.glob('world-*/stderr.log'))
    assert len(logs) == 1 and 'boot failure' in logs[0].read_text()


def test_two_worlds_isolated_error_warning_and_clean_close(tmp_path):
    normal = SharedWorker(log_worker, cfg(tmp_path), 2)
    bad = SharedWorker(log_worker, cfg(tmp_path, 'step_error'), 2)
    try:
        assert normal.call('warning') == 'warning'
        with pytest.raises(KitLogGateError, match='injected step error') as info:
            bad.call('step')
        assert info.value.robodojo_failure['category'] == 'kit_log_gate'
        assert info.value.robodojo_failure['cleanup_status'] == 'completed'
        assert info.value.robodojo_failure['kit_severity'] == 'error'
        assert normal.call('step') == 'step'
        with pytest.raises(RuntimeError, match='closed or needs'):
            bad.call('step')
    finally:
        bad.close(False)
        normal.close(False)
    dirs = list(tmp_path.glob('world-*'))
    assert len(dirs) == 2
    receipts = [json.loads((p / 'monitor.json').read_text()) for p in dirs]
    assert len({r['live_pid'] for r in receipts}) == 2
    assert all(r['counts'] == r['stored'] for r in receipts)
    assert sum('example warning' in (p / 'stdout.log').read_text() for p in dirs) == 1
    assert sum('injected step error' in (p / 'stderr.log').read_text() for p in dirs) == 1


def test_early_stream_close_fails_closed(tmp_path):
    worker = SharedWorker(log_worker, cfg(tmp_path, 'early_eof'), 2)
    try:
        with pytest.raises(KitLogGateError, match='stream closed') as caught:
            worker.call('early_eof')
        assert caught.value.robodojo_failure['recognized_kit_severity_counts']['complete'] is False
        assert 'stream_integrity_failure' in caught.value.robodojo_failure['recognized_kit_severity_counts']['incomplete_reasons']
    finally:
        worker.close(False)
    receipt = json.loads(next(tmp_path.glob('world-*/monitor.json')).read_text())
    assert 'inherited log stream closed' in receipt['failure']
    assert 'stdout' in receipt['closed_streams']


def test_kit_severity_accepts_only_verified_shape():
    assert kit_severity(b'2026-12-05T00:00:00Z [1,000ms] [Error] [omni] failure\n') == 'Error'
    assert kit_severity(b'2026-12-05T10:16:44Z [420,698ms] [Error] [robodojo_runtime.bridge] KIT_DIAG_INJECTED_ERROR_AT_WORLD_STEP\n') == 'Error'
    assert kit_severity(b'plain [Error] text\n') is None
    assert kit_severity(b'2026-12-05T00:00:00Z [1ms] [Warning] [physx] warning\n') == 'Warning'
    assert kit_severity(b'2026-12-05T00:00:00.123Z [1ms] [Error] [omni] x') == 'Error'
    assert kit_severity(b'2026-12-05T00:00:00.123456789Z [1ms] [Fatal] [omni] x') == 'Fatal'
    assert kit_severity(b'2026-12-05T00:00:00.1234567890Z [1ms] [Error] [omni] x') is None
    assert kit_severity((b'Z [' * 300000) + b'2026-12-05T00:00:00.123456Z [1ms] [Error] [omni]') == 'Error'
    assert kit_severity(b'2026-12-05T00:00:00Z [1ms] [Error] [' + b'x' * 1000) == 'Error'
    assert kit_severity(b'2026-12-05T00:00:00Z [1ms] [Error] ') is None


def test_spawn_pre_target_import_error_is_captured(tmp_path):
    import subprocess
    import sys
    fixture = Path(__file__).parent / 'fixtures' / 'log_spawn_startup.py'
    result = subprocess.run([sys.executable, str(fixture), str(tmp_path)], capture_output=True, text=True, timeout=15)
    assert result.returncode == 0, result.stdout + result.stderr
    assert 'EARLY_EVENT_CAUGHT' in result.stdout
    assert 'earliest spawn import' in next(tmp_path.glob('world-*/stderr.log')).read_text()


def test_transient_writer_backpressure_preserves_all_bytes(tmp_path, monkeypatch):
    import threading
    import robodojo_runtime.world_log_gate as module

    entered = threading.Event()
    release = threading.Event()
    original = module._write_all

    def delayed_write(file, data, stored, stream):
        entered.set()
        assert release.wait(2)
        original(file, data, stored, stream)

    monkeypatch.setattr(module, '_QUEUE_CHUNKS', 1)
    monkeypatch.setattr(module, '_write_all', delayed_write)
    gate = module.WorldLogGate(str(tmp_path), max_bytes=16384, retention='rolling')
    fd = gate._pipes['stdout'][1]
    try:
        os.write(fd, b'begin\n')
        assert entered.wait(2)
        os.write(fd, b'queued\n')
        deadline = time.monotonic() + 1
        while gate._events.empty() and time.monotonic() < deadline:
            time.sleep(.001)
        assert gate._events.full()
        os.write(fd, b'burst\n')
        while not gate._queue_waits and time.monotonic() < deadline:
            time.sleep(.001)
        assert gate._queue_waits == 1
    finally:
        release.set()
        for _, writefd in gate._pipes.values():
            os.close(writefd)
        assert gate.finish(None) is None
    assert (gate.directory / 'stdout.tail.current').read_bytes() == b'begin\nqueued\nburst\n'
    receipt = json.loads((gate.directory / 'monitor.json').read_text())
    assert receipt['full_raw_history_available']
    assert receipt['observed'] == receipt['stored']
    assert receipt['writer_queue']['waits'] == 1
    assert receipt['writer_queue']['longest_wait_s'] > 0


def test_bounded_writer_overflow_marks_monitor_unreliable(tmp_path, monkeypatch):
    import threading
    import robodojo_runtime.world_log_gate as module

    gate_open = threading.Event()
    def slow_write(file, data, stored, stream):
        gate_open.wait(timeout=3)
        return module._write_all_original(file, data, stored, stream)

    monkeypatch.setattr(module, '_QUEUE_CHUNKS', 1)
    monkeypatch.setattr(module, '_write_all_original', module._write_all, raising=False)
    monkeypatch.setattr(module, '_write_all', slow_write)
    gate = module.WorldLogGate(str(tmp_path))
    try:
        fd = gate._pipes['stdout'][1]
        for _ in range(64):
            os.write(fd, b'x' * 32768)
        deadline = time.monotonic() + 3
        while gate.failure is None and time.monotonic() < deadline:
            time.sleep(.01)
        assert 'queue overflow' in gate.failure
    finally:
        gate_open.set()
        for _, writefd in gate._pipes.values():
            os.close(writefd)
        assert gate.finish(None) is not None


def test_group_error_invalidates_peers_but_independent_owner_survives(tmp_path):
    import threading
    from robodojo_runtime.bridge import _SharedWorldGroup

    class Remote:
        def __init__(self, mode=None):
            self.worker = SharedWorker(log_worker, cfg(tmp_path, mode), 2)
        def call(self, method, *args):
            return self.worker.call(method, *args)
        def close(self, clear_cache):
            return self.worker.close(clear_cache)

    independent = Remote()
    group = _SharedWorldGroup.__new__(_SharedWorldGroup)
    group.lanes_per_world = 2
    group.reset_concurrency = 2
    group._zero_delay_cold_capture_pending = False
    group.worlds = [Remote('step_error'), Remote()]
    group._lock = threading.Lock()
    group._close_lock = threading.Lock()
    group._failure_cleanup_error = None
    try:
        with pytest.raises(KitLogGateError, match='injected step error') as caught:
            group.call('step', [0, 0, 0, 0])
        assert caught.value.robodojo_failure['kit_severity'] == 'error'
        assert group.worlds == []
        with pytest.raises(RuntimeError, match='group is closed'):
            group.call('step', [0, 0, 0, 0])
        assert independent.call('step') == 'step'
    finally:
        group.close(False)
        independent.close(False)


def test_error_cannot_race_successful_rpc_reply(tmp_path):
    worker = SharedWorker(log_worker, cfg(tmp_path, 'step_error_immediate'), 2)
    try:
        with pytest.raises(KitLogGateError, match='immediate error'):
            worker.call('step')
    finally:
        worker.close(False)


def _marker(gate, sequence):
    return b'\x00RLG:' + gate.fence_token + b':' + f'{sequence:016x}'.encode() + b'\x00'


def test_fragmented_fence_both_fds_and_unknown_binary(tmp_path):
    import socket
    import struct
    from robodojo_runtime.world_log_gate import WorldLogGate

    gate = WorldLogGate(str(tmp_path))
    try:
        out, err = gate._pipes['stdout'][1], gate._pipes['stderr'][1]
        marker = _marker(gate, 1)
        # An unrelated token is ordinary unknown data, not a fence.
        os.write(out, b'\x00RLG:wrong-token:0000000000000001\x00\n')
        os.write(out, b'\xffordinary text\n')
        for i in range(0, len(marker), 3):
            os.write(out, marker[i:i + 3])
        gate.fence_child.settimeout(.15)
        with pytest.raises(socket.timeout):
            gate.fence_child.recv(8)
        # Opposite fd's marker is also split; ACK cannot precede both.
        for i in range(0, len(marker), 2):
            os.write(err, marker[i:i + 2])
        gate.fence_child.settimeout(2)
        assert gate.fence_child.recv(8) == struct.pack('!Q', 1)
        assert gate.failure is None
    finally:
        for _, writefd in gate._pipes.values():
            os.close(writefd)
        assert gate.finish(None) is None
    assert (gate.directory / 'stdout.log').read_bytes().endswith(marker)
    assert (gate.directory / 'stderr.log').read_bytes().endswith(marker)
    assert gate.unknown_lines['stdout'] >= 2


def test_partial_line_crosses_fence_and_later_error_invalidates(tmp_path):
    import struct
    from robodojo_runtime.world_log_gate import WorldLogGate

    gate = WorldLogGate(str(tmp_path))
    try:
        out, err = gate._pipes['stdout'][1], gate._pipes['stderr'][1]
        marker = _marker(gate, 1)
        # A later-completed line is outside the fence's claim, not a false alarm.
        os.write(err, b'2026-12-05T00:00:00Z [3ms] [Err')
        os.write(out, marker)
        os.write(err, marker)
        gate.fence_child.settimeout(2)
        assert gate.fence_child.recv(8) == struct.pack('!Q', 1)
        assert gate.failure is None
        os.write(err, b'or] [omni.test] late completed line\n')
        deadline = time.monotonic() + 2
        while gate.failure is None and time.monotonic() < deadline:
            time.sleep(.01)
        assert 'late completed line' in gate.failure
    finally:
        for _, writefd in gate._pipes.values():
            os.close(writefd)
        assert gate.finish(None) is not None


def test_fragmented_error_crossing_two_fences_is_detected_without_newline(tmp_path):
    import socket
    import struct
    from robodojo_runtime.world_log_gate import WorldLogGate
    gate = WorldLogGate(str(tmp_path))
    try:
        out, err = gate._pipes['stdout'][1], gate._pipes['stderr'][1]
        os.write(err, b'x' * 20000 + b'2026-12-05T00:00:00.123Z [3ms] [Err')
        os.write(out, _marker(gate, 1)); os.write(err, _marker(gate, 1))
        gate.fence_child.settimeout(2)
        assert gate.fence_child.recv(8) == struct.pack('!Q', 1)
        os.write(err, b'or] [omni.test]')
        os.write(out, _marker(gate, 2)); os.write(err, _marker(gate, 2))
        gate.fence_child.settimeout(.3)
        with pytest.raises(socket.timeout):
            gate.fence_child.recv(8)
        assert 'Kit Error' in gate.failure
    finally:
        for _, writefd in gate._pipes.values():
            os.close(writefd)
        assert gate.finish(None) is not None


@pytest.mark.parametrize('channel', [b'', b'x' * 513, b'x' * 1000])
def test_known_error_prefix_with_open_or_long_channel_fails_closed(tmp_path, channel):
    import socket
    from robodojo_runtime.world_log_gate import WorldLogGate
    gate = WorldLogGate(str(tmp_path))
    try:
        out, err = gate._pipes['stdout'][1], gate._pipes['stderr'][1]
        os.write(err, b'2026-12-05T00:00:00Z [3ms] [Error] [' + channel)
        os.write(out, _marker(gate, 1)); os.write(err, _marker(gate, 1))
        gate.fence_child.settimeout(.3)
        with pytest.raises(socket.timeout):
            gate.fence_child.recv(8)
        assert 'Kit Error' in gate.failure
    finally:
        for _, writefd in gate._pipes.values():
            os.close(writefd)
        assert gate.finish(None) is not None


def test_repeated_fences_do_not_rescan_entire_unterminated_line(tmp_path, monkeypatch):
    import struct
    import robodojo_runtime.world_log_gate as module
    original, lengths = module.kit_severity, []
    def measured(line):
        lengths.append(len(line))
        return original(line)
    monkeypatch.setattr(module, 'kit_severity', measured)
    gate = module.WorldLogGate(str(tmp_path))
    try:
        out, err = gate._pipes['stdout'][1], gate._pipes['stderr'][1]
        os.write(err, b'x' * 300000)
        for i in range(1, 5):
            os.write(out, _marker(gate, i)); os.write(err, _marker(gate, i))
            gate.fence_child.settimeout(2)
            assert gate.fence_child.recv(8) == struct.pack('!Q', i)
        assert max(lengths) >= 300000
        assert sum(length > module._KIT_HEADER_OVERLAP for length in lengths) == 1
    finally:
        for _, writefd in gate._pipes.values():
            os.close(writefd)
        assert gate.finish(None) is None


def test_overlong_line_and_fence_same_read_fail_before_ack_queue(tmp_path, monkeypatch):
    import socket
    import robodojo_runtime.world_log_gate as module
    monkeypatch.setattr(module, '_MAX_LINE', 128)
    gate = module.WorldLogGate(str(tmp_path))
    real_put = gate._events.put_nowait
    observed = []
    def inspect_put(item):
        if item[0] == 'fence':
            observed.append(gate.failure)
        return real_put(item)
    monkeypatch.setattr(gate._events, 'put_nowait', inspect_put)
    try:
        out, err = gate._pipes['stdout'][1], gate._pipes['stderr'][1]
        marker = _marker(gate, 1)
        os.write(out, marker)
        os.write(err, b'x' * 140 + marker)
        gate.fence_child.settimeout(.3)
        with pytest.raises(socket.timeout):
            gate.fence_child.recv(8)
        assert 'log line exceeded' in gate.failure
        assert observed and all(x and 'log line exceeded' in x for x in observed)
    finally:
        for _, writefd in gate._pipes.values():
            os.close(writefd)
        assert gate.finish(None) is not None
    assert (gate.directory / 'stderr.log').read_bytes() == b'x' * 140 + marker


def test_overlong_line_before_incomplete_fence_fails_immediately(tmp_path, monkeypatch):
    import robodojo_runtime.world_log_gate as module
    monkeypatch.setattr(module, '_MAX_LINE', 128)
    gate = module.WorldLogGate(str(tmp_path))
    try:
        err = gate._pipes['stderr'][1]
        os.write(err, b'x' * 140 + _marker(gate, 1)[:20])
        deadline = time.monotonic() + 2
        while gate.failure is None and time.monotonic() < deadline:
            time.sleep(.01)
        assert 'log line exceeded' in gate.failure
    finally:
        for _, writefd in gate._pipes.values():
            os.close(writefd)
        assert gate.finish(None) is not None


def test_partial_fence_bytes_do_not_count_as_application_line(tmp_path, monkeypatch):
    import struct
    import robodojo_runtime.world_log_gate as module
    monkeypatch.setattr(module, '_MAX_LINE', 128)
    gate = module.WorldLogGate(str(tmp_path))
    try:
        out, err = gate._pipes['stdout'][1], gate._pipes['stderr'][1]
        marker = _marker(gate, 1)
        os.write(out, marker)
        os.write(err, b'x' * 120 + marker[:20])
        time.sleep(.1)
        assert gate.failure is None
        os.write(err, marker[20:])
        gate.fence_child.settimeout(2)
        assert gate.fence_child.recv(8) == struct.pack('!Q', 1)
        assert gate.failure is None
    finally:
        for _, writefd in gate._pipes.values():
            os.close(writefd)
        assert gate.finish(None) is None


def test_overlong_line_completed_after_fence_fails_closed(tmp_path, monkeypatch):
    import socket
    import struct
    import robodojo_runtime.world_log_gate as module
    monkeypatch.setattr(module, '_MAX_LINE', 128)
    gate = module.WorldLogGate(str(tmp_path))
    try:
        out, err = gate._pipes['stdout'][1], gate._pipes['stderr'][1]
        os.write(err, b'x' * 118)
        os.write(out, _marker(gate, 1)); os.write(err, _marker(gate, 1))
        gate.fence_child.settimeout(2)
        assert gate.fence_child.recv(8) == struct.pack('!Q', 1)
        os.write(err, b'x' * 20 + b'\n')
        os.write(out, _marker(gate, 2)); os.write(err, _marker(gate, 2))
        gate.fence_child.settimeout(.3)
        with pytest.raises(socket.timeout):
            gate.fence_child.recv(8)
        assert 'log line exceeded' in gate.failure
    finally:
        for _, writefd in gate._pipes.values():
            os.close(writefd)
        assert gate.finish(None) is not None
    raw = (gate.directory / 'stderr.log').read_bytes()
    assert raw == b'x' * 118 + _marker(gate, 1) + b'x' * 20 + b'\n' + _marker(gate, 2)


def test_overlong_unterminated_line_fails_closed(tmp_path):
    from robodojo_runtime.world_log_gate import WorldLogGate

    gate = WorldLogGate(str(tmp_path))
    try:
        fd = gate._pipes['stdout'][1]
        for _ in range(40):
            os.write(fd, b'x' * 32768)
        deadline = time.monotonic() + 2
        while gate.failure is None and time.monotonic() < deadline:
            time.sleep(.01)
        assert 'exceeded' in gate.failure
    finally:
        for _, writefd in gate._pipes.values():
            os.close(writefd)
        assert gate.finish(None) is not None


def test_short_writes_are_retried_and_zero_write_rejected():
    from robodojo_runtime.world_log_gate import _write_all

    class Partial:
        def __init__(self): self.data = bytearray()
        def write(self, view):
            n = min(3, len(view))
            self.data.extend(view[:n])
            return n
    sink = Partial()
    stored = {'stdout': 0}
    _write_all(sink, b'abcdefghij', stored, 'stdout')
    assert stored['stdout'] == 10
    assert sink.data == b'abcdefghij'

    class Broken:
        def write(self, view): return 0
    with pytest.raises(OSError):
        _write_all(Broken(), b'x', stored, 'stdout')


def test_concurrent_child_writes_are_drained_before_fence(tmp_path):
    import struct
    import threading
    from robodojo_runtime.world_log_gate import WorldLogGate

    gate = WorldLogGate(str(tmp_path))
    try:
        out, err = gate._pipes['stdout'][1], gate._pipes['stderr'][1]
        def write_lines(fd, prefix):
            for i in range(50):
                os.write(fd, f'{prefix}-{i}\n'.encode())
        threads = [threading.Thread(target=write_lines, args=(out, 'stdout')),
                   threading.Thread(target=write_lines, args=(err, 'stderr'))]
        for t in threads: t.start()
        for t in threads: t.join()
        marker = _marker(gate, 1)
        os.write(out, marker)
        os.write(err, marker)
        gate.fence_child.settimeout(2)
        assert gate.fence_child.recv(8) == struct.pack('!Q', 1)
        # Fence ACK is produced by the disk writer only after earlier pipe bytes.
        assert gate.stored == gate.counts
        assert gate.failure is None
    finally:
        for _, writefd in gate._pipes.values():
            os.close(writefd)
        assert gate.finish(None) is None
    assert (gate.directory / 'stdout.log').read_bytes().count(b'\n') == 50
    assert (gate.directory / 'stderr.log').read_bytes().count(b'\n') == 50


def test_detected_error_before_fence_cannot_ack(tmp_path):
    import socket
    from robodojo_runtime.world_log_gate import WorldLogGate

    gate = WorldLogGate(str(tmp_path))
    try:
        out, err = gate._pipes['stdout'][1], gate._pipes['stderr'][1]
        marker = _marker(gate, 1)
        os.write(out, marker)
        os.write(err, b'2026-12-05T00:00:00Z [3ms] [Error] [omni.test] pre-fence\n')
        os.write(err, marker)
        gate.fence_child.settimeout(.3)
        with pytest.raises(socket.timeout):
            gate.fence_child.recv(8)
        assert 'pre-fence' in gate.failure
    finally:
        for _, writefd in gate._pipes.values():
            os.close(writefd)
        assert gate.finish(None) is not None


def test_concurrent_descendant_pipe_output_precedes_fence(tmp_path):
    import struct
    from robodojo_runtime.world_log_gate import WorldLogGate

    gate = WorldLogGate(str(tmp_path))
    try:
        out, err = gate._pipes['stdout'][1], gate._pipes['stderr'][1]
        import subprocess
        import sys
        code = "import os; [os.write(1, f'child-{i}\\n'.encode()) for i in range(50)]"
        subprocess.run([sys.executable, '-c', code], stdout=out, check=True, timeout=3)
        marker = _marker(gate, 1)
        os.write(out, marker)
        os.write(err, marker)
        gate.fence_child.settimeout(2)
        assert gate.fence_child.recv(8) == struct.pack('!Q', 1)
        raw = (gate.directory / 'stdout.log').read_bytes()
        assert raw.index(b'child-49\n') < raw.index(marker)
        assert gate.failure is None
    finally:
        for _, writefd in gate._pipes.values():
            os.close(writefd)
        assert gate.finish(None) is None


def test_writer_failure_fails_closed_without_blocking_reader(tmp_path, monkeypatch):
    import robodojo_runtime.world_log_gate as module

    def fail_write(file, data, stored, stream):
        raise OSError('injected disk failure')
    monkeypatch.setattr(module, '_write_all', fail_write)
    gate = module.WorldLogGate(str(tmp_path))
    try:
        os.write(gate._pipes['stdout'][1], b'data\n')
        deadline = time.monotonic() + 2
        while gate.failure is None and time.monotonic() < deadline:
            time.sleep(.01)
        assert 'injected disk failure' in gate.failure
        # Reader remains usable while the writer is unavailable.
        for _ in range(16):
            os.write(gate._pipes['stdout'][1], b'x' * 32768)
    finally:
        for _, writefd in gate._pipes.values():
            os.close(writefd)
        assert gate.finish(None) is not None


def test_reader_exception_fails_closed(tmp_path, monkeypatch):
    import robodojo_runtime.world_log_gate as module

    gate = module.WorldLogGate(str(tmp_path))
    fd = gate._pipes['stdout'][0]
    real_read = os.read
    def fail_read(which, count):
        if which == fd:
            raise OSError('injected reader failure')
        return real_read(which, count)
    monkeypatch.setattr(module.os, 'read', fail_read)
    try:
        os.write(gate._pipes['stdout'][1], b'data\n')
        deadline = time.monotonic() + 2
        while gate.failure is None and time.monotonic() < deadline:
            time.sleep(.01)
        assert 'stream read failed' in gate.failure
    finally:
        for _, writefd in gate._pipes.values():
            try: os.close(writefd)
            except OSError: pass
        assert gate.finish(None) is not None
    summary = gate.severity_summary()
    assert summary['complete'] is False
    assert 'stream_integrity_failure' in summary['incomplete_reasons']


def test_group_retains_peer_incomplete_severity_summary():
    import threading
    from concurrent.futures import Future
    from robodojo_runtime.bridge import _SharedWorldGroup
    from robodojo_runtime.failure import record_failure
    primary = record_failure(RuntimeError('primary'), phase='step', category='worker_error',
                             state_invalid=True, cleanup_status='completed')
    peer = record_failure(KitLogGateError('peer'), phase='step', category='kit_log_gate',
                          state_invalid=True, cleanup_status='completed', kit_severity='error')
    peer.robodojo_failure['recognized_kit_severity_counts'] = {
        'error': 1, 'fatal': 0, 'complete': False,
        'incomplete_reasons': ['stream_integrity_failure']}
    f0, f1 = Future(), Future()
    f0.set_exception(primary); f1.set_exception(peer)
    _SharedWorldGroup._collect_parallel_kit_events(primary, 0, [(0, f0), (1, f1)])
    group = _SharedWorldGroup.__new__(_SharedWorldGroup)
    group.worlds = []
    group._close_lock = threading.Lock()
    group._failure_cleanup_error = None
    group._record_group_failure(primary, 'step')
    summary = primary.robodojo_failure['world_kit_severity_summaries'][0]
    assert summary['world_index'] == 1
    assert summary['error'] == 1 and summary['fatal'] == 0
    assert summary['complete'] is False
    assert summary['incomplete_reasons'] == ['stream_integrity_failure']


def test_concurrent_close_during_log_error_is_bounded(tmp_path):
    import threading

    worker = SharedWorker(log_worker, cfg(tmp_path, 'step_error'), 2)
    seen = []
    def call():
        try:
            worker.call('step')
        except BaseException as error:
            seen.append(error)
    t = threading.Thread(target=call)
    t.start()
    time.sleep(.02)
    try:
        worker.close(False)
    except (RuntimeError, TimeoutError) as error:
        seen.append(error)
    t.join(timeout=12)
    assert not t.is_alive()
    assert seen  # close/error race may change which error is observed, never success
    receipt = json.loads(next(tmp_path.glob('world-*/monitor.json')).read_text())
    if receipt['failure'] and 'Kit Error' in receipt['failure']:
        assert any(isinstance(error, KitLogGateError) and
                   error.robodojo_failure['kit_severity'] == 'error' for error in seen)


def test_gate_error_survives_reported_reap_failure(tmp_path, monkeypatch):
    from robodojo_runtime.worker_lifecycle import FramedSocket
    worker = SharedWorker(log_worker, cfg(tmp_path), 2)
    original_recv = FramedSocket.recv
    def inject_status(channel, *args, **kwargs):
        result = original_recv(channel, *args, **kwargs)
        if channel.socket is worker._control:
            return (result[0], 'RoboDojo log gate: Kit Error on stderr: synthetic', 'reap timed out')
        return result
    monkeypatch.setattr(FramedSocket, 'recv', inject_status)
    with pytest.raises(KitLogGateError, match='Kit Error') as caught:
        worker.close(False)
    assert caught.value.robodojo_failure['kit_severity'] == 'error'
    assert caught.value.robodojo_failure['cleanup_status'] == 'failed'
    assert 'reap timed out' in str(caught.value.__cause__)


def test_closed_during_call_reports_gate_error_after_other_thread_cleanup():
    import threading
    worker = SharedWorker.__new__(SharedWorker)
    worker._done = threading.Event()
    worker._done.set()
    worker._timeouts = {'close': 1}
    worker._cleanup_failure = None
    worker._log_failure = 'RoboDojo log gate: Kit Error on stderr: synthetic'
    original = EOFError('socket closed during concurrent close')
    with pytest.raises(KitLogGateError) as caught:
        worker._raise_closed_during_call('step', original)
    assert caught.value.__cause__ is original
    assert caught.value.robodojo_failure == {
        'phase': 'step', 'category': 'kit_log_gate', 'state_invalid': True,
        'cleanup_status': 'completed', 'kit_severity': 'error'}


def test_unterminated_unknown_line_is_preserved_without_false_alarm(tmp_path):
    from robodojo_runtime.world_log_gate import WorldLogGate
    gate = WorldLogGate(str(tmp_path))
    os.write(gate._pipes['stdout'][1], b'ordinary output without newline')
    for _, writefd in gate._pipes.values():
        os.close(writefd)
    assert gate.finish(None) is None
    assert gate.unterminated_lines['stdout'] == 1
    assert gate.unknown_lines['stdout'] == 1
    assert (gate.directory / 'stdout.log').read_bytes() == b'ordinary output without newline'


def test_complete_kit_error_without_newline_is_detected_at_eof(tmp_path):
    from robodojo_runtime.world_log_gate import WorldLogGate
    gate = WorldLogGate(str(tmp_path))
    os.write(gate._pipes['stderr'][1], b'2026-12-05T00:00:00Z [3ms] [Error] [omni.test] no newline')
    for _, writefd in gate._pipes.values():
        os.close(writefd)
    assert 'no newline' in gate.finish(None)


def test_later_async_error_invalidates_next_operation(tmp_path):
    worker = SharedWorker(log_worker, cfg(tmp_path), 2)
    assert worker.call('arm_async_error') == 'arm_async_error'
    time.sleep(.5)
    with pytest.raises(KitLogGateError, match='later error') as info:
        worker.call('step')
    assert info.value.robodojo_failure['state_invalid'] is True
    assert info.value.robodojo_failure['cleanup_status'] == 'completed'
    worker.close(False)


def test_later_async_error_is_reported_by_close(tmp_path):
    worker = SharedWorker(log_worker, cfg(tmp_path), 2)
    assert worker.call('arm_async_error') == 'arm_async_error'
    time.sleep(.5)
    with pytest.raises(KitLogGateError, match='later error'):
        worker.close(False)


def test_unresponsive_world_is_killed_and_reaped_without_deadlock(tmp_path):
    config = cfg(tmp_path, 'ignore_term')
    config['shared_world_log_monitor']['graceful_teardown_s'] = .25
    worker = SharedWorker(log_worker, config, 2)
    start = time.monotonic()
    with pytest.raises(KitLogGateError, match='injected step error') as info:
        worker.call('step')
    assert time.monotonic() - start < 9
    assert info.value.robodojo_failure['cleanup_status'] == 'failed'
    with pytest.raises(RuntimeError, match='cleanup previously failed'):
        worker.close(False)


def test_log_gate_error_metadata_survives_exception_pickle():
    import pickle
    from robodojo_runtime.failure import record_failure
    error = KitLogGateError('test')
    record_failure(error, phase='step', category='kit_log_gate', state_invalid=True,
                   cleanup_status='completed', kit_severity='error')
    restored = pickle.loads(pickle.dumps(error))
    assert isinstance(restored, KitLogGateError)
    assert restored.robodojo_failure['kit_severity'] == 'error'


def test_nonexistent_log_directory_fails_in_supervisor_without_worker(tmp_path):
    missing = tmp_path / 'missing'
    with pytest.raises(KitLogGateError, match='directory creation failed') as info:
        SharedWorker(log_worker, cfg(missing), 2)
    assert info.value.robodojo_failure['category'] == 'kit_log_gate'
    assert info.value.robodojo_failure['kit_severity'] == 'unknown'
    assert info.value.robodojo_failure['cleanup_status'] == 'completed'


@pytest.mark.parametrize('severity', ['Error', 'Fatal'])
@pytest.mark.parametrize('message', [b'', b' message without newline'])
@pytest.mark.parametrize('fraction', ['', '.123', '.123456'])
def test_recognizable_unterminated_kit_error_cannot_pass_fence(tmp_path, severity, message, fraction):
    import socket
    from robodojo_runtime.world_log_gate import WorldLogGate

    gate = WorldLogGate(str(tmp_path))
    try:
        out, err = gate._pipes['stdout'][1], gate._pipes['stderr'][1]
        marker = _marker(gate, 1)
        record = f'2026-12-05T00:00:00{fraction}Z [3ms] [{severity}] [omni.test]'.encode() + message
        for i in range(0, len(record), 3):
            os.write(err, record[i:i + 3])
        os.write(out, marker)
        os.write(err, marker)
        gate.fence_child.settimeout(.3)
        with pytest.raises(socket.timeout):
            gate.fence_child.recv(8)
        assert f'Kit {severity}' in gate.failure
    finally:
        for _, writefd in gate._pipes.values():
            os.close(writefd)
        assert gate.finish(None) is not None


def test_close_ack_then_stdout_eof_during_slow_cleanup_is_not_error(tmp_path):
    worker = SharedWorker(log_worker, cfg(tmp_path, 'slow_close'), 2)
    start = time.monotonic()
    worker.close(False)
    assert 0.8 <= time.monotonic() - start < 4
    receipt = json.loads(next(tmp_path.glob('world-*/monitor.json')).read_text())
    assert receipt['failure'] is None


def test_close_error_after_ack_has_original_cause_and_failure_metadata(tmp_path):
    worker = SharedWorker(log_worker, cfg(tmp_path, 'close_error'), 2)
    with pytest.raises(KitLogGateError, match='close failure') as info:
        worker.close(False)
    assert info.value.robodojo_failure['category'] == 'kit_log_gate'
    assert info.value.robodojo_failure['phase'] == 'close'
    assert info.value.robodojo_failure['cleanup_status'] == 'completed'
    assert info.value.robodojo_failure['kit_severity'] == 'error'


def test_group_close_event_error_is_not_a_cleanup_failure(tmp_path):
    import threading
    from robodojo_runtime.bridge import _SharedWorldGroup

    class Remote:
        def __init__(self):
            self.worker = SharedWorker(log_worker, cfg(tmp_path, 'close_error'), 2)
        def close(self, clear_cache):
            self.worker.close(clear_cache)

    group = _SharedWorldGroup.__new__(_SharedWorldGroup)
    group.worlds = [Remote()]
    group._close_lock = threading.Lock()
    group._failure_cleanup_error = None
    with pytest.raises(KitLogGateError, match='close failure') as info:
        group.close(False)
    assert info.value.robodojo_failure['cleanup_status'] == 'completed'
    assert group._failure_event_error is info.value
    assert group._failure_cleanup_error is None
    assert group.worlds == []
    group.close(False)


def test_group_close_retains_later_real_cleanup_error():
    import threading
    from robodojo_runtime.bridge import _SharedWorldGroup
    from robodojo_runtime.failure import record_failure

    event = record_failure(KitLogGateError('close event'), phase='close', category='kit_log_gate',
                           state_invalid=True, cleanup_status='completed', kit_severity='error')
    failure = RuntimeError('second World could not be reaped')
    class Remote:
        def __init__(self, error): self.error = error
        def close(self, clear_cache): raise self.error
    group = _SharedWorldGroup.__new__(_SharedWorldGroup)
    group.worlds = [Remote(event), Remote(failure)]
    group._close_lock = threading.Lock()
    group._failure_cleanup_error = None
    with pytest.raises(KitLogGateError, match='close event') as info:
        group.close(False)
    assert info.value is event
    assert event.robodojo_failure['cleanup_status'] == 'failed'
    assert group._close_errors == (event, failure)
    assert group._failure_cleanup_error is failure
    with pytest.raises(RuntimeError, match='cleanup previously failed') as later:
        group.close(False)
    assert later.value.__cause__ is failure


def test_group_primary_error_exposes_all_secondary_kit_events():
    import threading
    from robodojo_runtime.bridge import _SharedWorldGroup
    from robodojo_runtime.failure import record_failure

    def event(severity, cleanup):
        return record_failure(KitLogGateError('private details'), phase='close', category='kit_log_gate',
                              state_invalid=True, cleanup_status=cleanup, kit_severity=severity)
    class Remote:
        def __init__(self, error): self.error = error
        def close(self, clear_cache): raise self.error
    group = _SharedWorldGroup.__new__(_SharedWorldGroup)
    group.worlds = [Remote(event('error', 'completed')), Remote(event('fatal', 'failed'))]
    group._close_lock = threading.Lock()
    group._failure_cleanup_error = None
    primary = RuntimeError('original step failed')
    group._record_group_failure(primary, 'step')
    assert primary.robodojo_failure['category'] == 'worker_error'
    assert primary.robodojo_failure['cleanup_status'] == 'failed'
    events = primary.robodojo_failure['secondary_kit_events']
    assert [(x['kit_severity'], x['cleanup_status']) for x in events] == [
        ('error', 'completed'), ('fatal', 'failed')]
    assert [x['world_index'] for x in events] == [0, 1]
    assert all('private details' not in str(x) for x in events)

    cloudpickle = pytest.importorskip('ray.cloudpickle')
    restored = cloudpickle.loads(cloudpickle.dumps(primary))
    assert str(restored) == 'original step failed'
    assert restored.robodojo_failure == primary.robodojo_failure


def test_group_direct_close_reports_second_event_without_changing_cleanup_state():
    import threading
    from robodojo_runtime.bridge import _SharedWorldGroup
    from robodojo_runtime.failure import record_failure

    def event(severity):
        return record_failure(KitLogGateError('event'), phase='close', category='kit_log_gate',
                              state_invalid=True, cleanup_status='completed', kit_severity=severity)
    class Remote:
        def __init__(self, error): self.error = error
        def close(self, clear_cache): raise self.error
    group = _SharedWorldGroup.__new__(_SharedWorldGroup)
    group.worlds = [Remote(event('error')), Remote(event('fatal'))]
    group._close_lock = threading.Lock()
    group._failure_cleanup_error = None
    with pytest.raises(KitLogGateError) as caught:
        group.close(False)
    assert caught.value.robodojo_failure['cleanup_status'] == 'completed'
    assert caught.value.robodojo_failure['secondary_kit_events'] == [{
        'category': 'kit_log_gate', 'world_index': 1, 'phase': 'close',
        'kit_severity': 'fatal', 'cleanup_status': 'completed'}]
    group.close(False)


def test_kit_error_after_unterminated_native_progress_is_detected_before_fence(tmp_path):
    import socket
    from robodojo_runtime.world_log_gate import WorldLogGate

    gate = WorldLogGate(str(tmp_path))
    try:
        out, err = gate._pipes['stdout'][1], gate._pipes['stderr'][1]
        marker = _marker(gate, 1)
        os.write(err, b'unterminated native progress: ')
        record = b'2026-12-05T00:00:00Z [3ms] [Error] [omni.test] injected\n'
        for i in range(0, len(record), 3):
            os.write(err, record[i:i + 3])
        os.write(out, marker)
        os.write(err, marker)
        gate.fence_child.settimeout(.3)
        with pytest.raises(socket.timeout):
            gate.fence_child.recv(8)
        assert 'Kit Error' in gate.failure
    finally:
        for _, writefd in gate._pipes.values():
            os.close(writefd)
        assert gate.finish(None) is not None
    assert b'unterminated native progress: ' + record in (gate.directory / 'stderr.log').read_bytes()


def test_per_world_byte_limit_fails_closed_and_reports_discard(tmp_path):
    from robodojo_runtime.world_log_gate import WorldLogGate
    gate = WorldLogGate(str(tmp_path), max_bytes=128)
    try:
        os.write(gate._pipes['stdout'][1], b'abcdefgh\n' * 100)
        deadline = time.monotonic() + 2
        while gate.failure is None and time.monotonic() < deadline:
            time.sleep(.01)
        assert 'max_bytes=128' in gate.failure
    finally:
        for _, writefd in gate._pipes.values():
            os.close(writefd)
        assert gate.finish(None) is not None
    receipt = json.loads((gate.directory / 'monitor.json').read_text())
    assert sum(receipt['counts'].values()) == 128
    assert sum(receipt['discarded'].values()) > 0
    assert receipt['counts'] == receipt['stored']
    assert (gate.directory / 'stdout.log').stat().st_size == 128


@pytest.mark.parametrize('value', [0, -1, True, 1.5, 2**40 + 1])
def test_invalid_log_byte_limits_rejected(tmp_path, value):
    with pytest.raises(ValueError, match='max_bytes'):
        log_gate_config({'shared_world_log_monitor': {'directory': str(tmp_path), 'max_bytes': value}})


def test_byte_limit_reaches_owner_and_invalidates_world(tmp_path):
    config = cfg(tmp_path)
    config['shared_world_log_monitor']['max_bytes'] = 4096
    worker = SharedWorker(log_worker, config, 2)
    with pytest.raises(KitLogGateError, match='byte limit exceeded') as info:
        worker.call('limit')
    assert info.value.robodojo_failure['category'] == 'kit_log_gate'
    assert info.value.robodojo_failure['kit_severity'] == 'unknown'
    assert info.value.robodojo_failure['cleanup_status'] == 'completed'
    worker.close(False)


def test_marker_free_view_is_separate_and_preserves_raw_bytes(tmp_path):
    import hashlib
    from robodojo_runtime.render_log_view import render
    token = 'a' * 32
    marker = b'\x00RLG:' + token.encode() + b':0000000000000001\x00'
    near = b'\x00RLG:' + token.encode() + b':000000000000000z\x00'
    raw = b'hello\xff' + marker + b'world\n' + near + b'end'
    source = tmp_path / 'raw'
    target = tmp_path / 'view'
    source.write_bytes(raw)
    info = render(source, target, token, chunk_size=7)
    assert source.read_bytes() == raw
    assert target.read_bytes() == b'hello\xffworld\n' + near + b'end'
    assert info['raw_sha256'] == hashlib.sha256(raw).hexdigest()
    assert info['removed_fence_markers'] == 1


def test_early_writer_failure_receipt_retains_final_identity(tmp_path, monkeypatch):
    import robodojo_runtime.world_log_gate as module
    def fail_write(*args):
        raise OSError('synthetic disk failure')
    monkeypatch.setattr(module, '_write_all', fail_write)
    gate = module.WorldLogGate(str(tmp_path))
    os.write(gate._pipes['stdout'][1], b'test log\n')
    deadline = time.monotonic() + 3
    while gate._writer.is_alive() and time.monotonic() < deadline:
        time.sleep(.01)
    assert not gate._writer.is_alive()
    for _, fd in gate._pipes.values():
        os.close(fd)
    assert 'log writer failed' in gate.finish(12345, 67890)
    receipt = json.loads((gate.directory / 'monitor.json').read_text())
    assert (receipt['live_pid'], receipt['live_start_ticks']) == (12345, 67890)
    assert 'log writer failed' in receipt['failure']
    assert receipt['writer_alive'] is False


def test_receipt_io_stall_fails_closed_with_bounded_wait(tmp_path, monkeypatch):
    import threading
    from robodojo_runtime.world_log_gate import WorldLogGate
    gate = WorldLogGate(str(tmp_path))
    release = threading.Event()
    monkeypatch.setattr(gate, '_persist_receipt', lambda: release.wait(10))
    for _, fd in gate._pipes.values():
        os.close(fd)
    start = time.monotonic()
    try:
        assert 'receipt write did not finish' in gate.finish(None)
        assert time.monotonic() - start < 4
    finally:
        release.set()


def test_receipt_includes_supervisor_cleanup_failure_separately(tmp_path):
    from robodojo_runtime.world_log_gate import WorldLogGate
    gate = WorldLogGate(str(tmp_path))
    for _, fd in gate._pipes.values():
        os.close(fd)
    assert gate.finish(12345, None, 'synthetic reap failure') is None
    receipt = json.loads((gate.directory / 'monitor.json').read_text())
    assert receipt['live_pid'] == 12345
    assert receipt['live_start_ticks'] is None
    assert receipt['failure'] is None
    assert receipt['supervisor_cleanup_failure'] == 'synthetic reap failure'


def test_stuck_owned_tracker_is_bounded_and_force_stopped(monkeypatch):
    import subprocess
    import sys
    import robodojo_runtime.worker_lifecycle as lifecycle
    child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])
    monkeypatch.setattr(lifecycle, '_KILL_GRACE', .2)
    try:
        pidfd = lifecycle.open_pidfd(child.pid)
        with pytest.raises(TimeoutError, match='required SIGKILL'):
            lifecycle._finish_owned_tracker((child.pid, 0, 0), pidfd)
        # The helper reaped this isolated child. There must be no live process
        # associated with its original identity after the bounded cleanup.
        assert not Path(f'/proc/{child.pid}').exists()
    finally:
        if child.poll() is None:
            child.kill()
            child.wait(timeout=2)


def test_worker_failure_retains_same_world_kit_event_during_graceful_close(tmp_path):
    config = cfg(tmp_path, 'worker_error_close_gate')
    config['shared_world_initialization_timeout_s'] = 20
    worker = SharedWorker(log_worker, config, 2)
    try:
        with pytest.raises(RuntimeError, match='original worker failure') as caught:
            worker.call('step')
        info = caught.value.robodojo_failure
        assert info['category'] == 'worker_error'
        assert info['cleanup_status'] == 'completed'
        assert info['secondary_kit_events'] == [{
            'category': 'kit_log_gate', 'world_index': None, 'phase': 'close',
            'kit_severity': 'error', 'cleanup_status': 'completed'}]
    finally:
        worker.close(False)


def test_group_preserves_same_world_and_peer_kit_events():
    import threading
    from robodojo_runtime.bridge import _SharedWorldGroup
    from robodojo_runtime.failure import record_failure
    original = record_failure(RuntimeError('original worker failure'), phase='step', category='worker_error',
                              state_invalid=True, cleanup_status='completed')
    original.robodojo_failure['secondary_kit_events'] = [{
        'category': 'kit_log_gate', 'world_index': None, 'phase': 'close',
        'kit_severity': 'error', 'cleanup_status': 'completed'}]
    peer = record_failure(KitLogGateError('event'), phase='close', category='kit_log_gate',
                          state_invalid=True, cleanup_status='failed', kit_severity='fatal')
    class Remote:
        def close(self, _): raise peer
    group = _SharedWorldGroup.__new__(_SharedWorldGroup)
    group.worlds = [Remote()]
    group._close_lock = threading.Lock()
    group._failure_cleanup_error = None
    group._record_group_failure(original, 'step')
    info = original.robodojo_failure
    assert info['category'] == 'worker_error' and info['cleanup_status'] == 'failed'
    assert [(e['world_index'], e['kit_severity'], e['cleanup_status'])
            for e in info['secondary_kit_events']] == [
                (None, 'error', 'completed'), (0, 'fatal', 'failed')]
    cloudpickle = pytest.importorskip('ray.cloudpickle')
    assert cloudpickle.loads(cloudpickle.dumps(original)).robodojo_failure == info


@pytest.mark.parametrize('mode,expected', [('startup_error', 'kit_log_gate'),
                                            ('startup_hang', 'initialization_timeout')])
def test_initialization_deadline_and_gate_preserve_correct_failure(tmp_path, mode, expected):
    config = cfg(tmp_path, mode)
    config['shared_world_initialization_timeout_s'] = 1.5 if mode == 'startup_hang' else 5
    with pytest.raises((TimeoutError, KitLogGateError)) as caught:
        SharedWorker(log_worker, config, 2)
    assert caught.value.robodojo_failure['category'] == expected
    assert caught.value.robodojo_failure['state_invalid'] is True
    assert caught.value.robodojo_failure['cleanup_status'] == 'completed'
    if mode == 'startup_error':
        assert caught.value.robodojo_failure['kit_severity'] == 'error'


def test_startup_reported_failure_stays_primary_if_cleanup_finds_kit_event(tmp_path, monkeypatch):
    import robodojo_runtime.worker_lifecycle as lifecycle
    original_abort = lifecycle.SharedWorker._abort
    def abort_with_event(self, error):
        cleaned = original_abort(self, error)
        self._log_failure = 'RoboDojo log gate: Kit Error on stderr: secondary'
        return cleaned
    monkeypatch.setattr(lifecycle.SharedWorker, '_abort', abort_with_event)
    config = cfg(tmp_path, 'startup_worker_failure')
    config['shared_world_initialization_timeout_s'] = 8
    with pytest.raises(RuntimeError, match='original startup failure') as caught:
        SharedWorker(log_worker, config, 2)
    assert caught.value.robodojo_failure['category'] == 'worker_error'
    assert caught.value.robodojo_failure['secondary_kit_events'] == [{
        'category': 'kit_log_gate', 'world_index': None, 'phase': 'startup',
        'kit_severity': 'error', 'cleanup_status': 'completed'}]


def test_group_constructor_preserves_startup_secondary_event(monkeypatch):
    import robodojo_runtime.bridge as bridge
    from robodojo_runtime.failure import record_failure
    primary = record_failure(RuntimeError('original startup failure'), phase='startup', category='worker_error',
                             state_invalid=True, cleanup_status='completed')
    primary.robodojo_failure['secondary_kit_events'] = [{
        'category': 'kit_log_gate', 'world_index': None, 'phase': 'startup',
        'kit_severity': 'error', 'cleanup_status': 'completed'}]
    def fail(*args, **kwargs): raise primary
    monkeypatch.setattr(bridge, '_RemoteEnv', fail)
    with pytest.raises(RuntimeError, match='original startup failure') as caught:
        bridge._SharedWorldGroup({}, 1, 1)
    assert caught.value is primary
    assert primary.robodojo_failure['secondary_kit_events'][0]['world_index'] == 0


def test_group_collects_simultaneous_kit_events_without_losing_primary():
    import threading
    import numpy as np
    from robodojo_runtime.bridge import _SharedWorldGroup
    from robodojo_runtime.failure import record_failure
    barrier = threading.Barrier(2)
    class World:
        def __init__(self, severity): self.severity = severity
        def call(self, method, *args):
            barrier.wait(timeout=3)
            raise record_failure(KitLogGateError(self.severity), phase='step', category='kit_log_gate',
                                 state_invalid=True, cleanup_status='completed', kit_severity=self.severity)
        def close(self, clear_cache): pass
    group = _SharedWorldGroup.__new__(_SharedWorldGroup)
    group.worlds = [World('error'), World('fatal')]
    group.lanes_per_world = 1
    group.reset_concurrency = 2
    group._zero_delay_cold_capture_pending = False
    group._lock, group._close_lock = threading.Lock(), threading.Lock()
    group._failure_cleanup_error = group._failure_event_error = None
    with pytest.raises(KitLogGateError) as caught:
        group.call('step', np.zeros((2, 1, 1)))
    info = caught.value.robodojo_failure
    assert info['category'] == 'kit_log_gate' and info['cleanup_status'] == 'completed'
    assert len(info['secondary_kit_events']) == 1
    event = info['secondary_kit_events'][0]
    assert {info['kit_severity'], event['kit_severity']} == {'error', 'fatal'}
    assert event['world_index'] in (0, 1) and event['cleanup_status'] == 'completed'


def test_group_failure_diagnostic_drain_does_not_wait_forever_for_peer():
    import threading
    import numpy as np
    from robodojo_runtime.bridge import _SharedWorldGroup
    release, running = threading.Event(), threading.Event()
    class World:
        def __init__(self, stuck): self.stuck = stuck
        def call(self, method, *args):
            if self.stuck:
                running.set()
                release.wait(5)
                return []
            assert running.wait(2)
            raise RuntimeError('primary')
        def close(self, clear_cache): pass
    group = _SharedWorldGroup.__new__(_SharedWorldGroup)
    group.worlds = [World(False), World(True)]
    group.lanes_per_world = 1
    group.reset_concurrency = 2
    group._zero_delay_cold_capture_pending = False
    group._lock, group._close_lock = threading.Lock(), threading.Lock()
    group._failure_cleanup_error = group._failure_event_error = None
    start = time.monotonic()
    try:
        with pytest.raises(RuntimeError, match='primary') as caught:
            group.call('step', np.zeros((2, 1, 1)))
        assert time.monotonic() - start < 3
        assert caught.value.robodojo_failure['unobserved_peer_worlds'] == [1]
    finally:
        release.set()


@pytest.mark.parametrize('interrupt_type', [KeyboardInterrupt, SystemExit])
def test_group_close_continues_after_interrupt_and_retains_failed_handle(interrupt_type):
    import threading
    from robodojo_runtime.bridge import _SharedWorldGroup
    attempted = []
    class World:
        def __init__(self, name): self.name = name
        def close(self, clear_cache):
            attempted.append(self.name)
            if self.name == 'first': raise interrupt_type('injected')
    first, second = World('first'), World('second')
    group = _SharedWorldGroup.__new__(_SharedWorldGroup)
    group.worlds = [first, second]
    group._close_lock = threading.Lock()
    group._failure_cleanup_error = group._failure_event_error = None
    with pytest.raises(interrupt_type):
        group.close(False)
    assert attempted == ['first', 'second']
    assert group.worlds == []
    assert group._failed_close_worlds == ((0, first),)
    assert isinstance(group._failure_cleanup_error, interrupt_type)
    with pytest.raises(RuntimeError, match='cleanup previously failed'):
        group.close(False)
    assert attempted == ['first', 'second']


def test_group_interrupt_during_wait_closes_peers_without_unbounded_executor_wait(monkeypatch):
    import threading
    import numpy as np
    import robodojo_runtime.bridge as bridge
    from robodojo_runtime.bridge import _SharedWorldGroup
    release = threading.Event()
    started = threading.Barrier(3)
    finished = [threading.Event(), threading.Event()]
    attempted = []
    class World:
        def __init__(self, index): self.index = index
        def call(self, method, *args):
            try:
                started.wait(timeout=3)
                release.wait(8)
                return []
            finally:
                finished[self.index].set()
        def close(self, clear_cache): attempted.append(self.index)
    group = _SharedWorldGroup.__new__(_SharedWorldGroup)
    group.worlds = [World(0), World(1)]
    group.lanes_per_world = 1
    group.reset_concurrency = 2
    group._zero_delay_cold_capture_pending = False
    group._lock, group._close_lock = threading.Lock(), threading.Lock()
    group._failure_cleanup_error = group._failure_event_error = None
    original_wait = bridge.wait
    first = True
    def interrupted_wait(*args, **kwargs):
        nonlocal first
        if first:
            first = False
            started.wait(timeout=3)
            raise KeyboardInterrupt('injected while waiting')
        return original_wait(*args, **kwargs)
    monkeypatch.setattr(bridge, 'wait', interrupted_wait)
    start = time.monotonic()
    try:
        with pytest.raises(KeyboardInterrupt, match='injected while waiting') as caught:
            group.call('step', np.zeros((2, 1, 1)))
        assert time.monotonic() - start < 3
        assert attempted == [0, 1]
        assert caught.value.robodojo_failure['unobserved_peer_worlds'] == [0, 1]
    finally:
        release.set()
        assert all(event.wait(3) for event in finished)


@pytest.mark.parametrize('fail_at', [1, 2])
def test_group_partial_thread_submission_failure_preserves_error(monkeypatch, fail_at):
    import threading
    import numpy as np
    import robodojo_runtime.bridge as bridge
    from robodojo_runtime.bridge import _SharedWorldGroup
    release = threading.Event()
    finished = threading.Event()
    attempted = []
    class World:
        def __init__(self, index): self.index = index
        def call(self, method, *args):
            try: release.wait(8)
            finally: finished.set()
            return []
        def close(self, clear_cache): attempted.append(self.index)
    group = _SharedWorldGroup.__new__(_SharedWorldGroup)
    group.worlds = [World(0), World(1)]
    group.lanes_per_world = 1
    group.reset_concurrency = 2
    group._zero_delay_cold_capture_pending = False
    group._lock, group._close_lock = threading.Lock(), threading.Lock()
    group._failure_cleanup_error = group._failure_event_error = None
    real_pool = bridge.ThreadPoolExecutor
    class FailingPool(real_pool):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.submissions = 0
        def submit(self, *args, **kwargs):
            self.submissions += 1
            if self.submissions == fail_at:
                raise RuntimeError('injected thread creation failure')
            return super().submit(*args, **kwargs)
    monkeypatch.setattr(bridge, 'ThreadPoolExecutor', FailingPool)
    try:
        with pytest.raises(RuntimeError, match='injected thread creation failure') as caught:
            group.call('step', np.zeros((2, 1, 1)))
        assert attempted == [0, 1]
        if fail_at == 2:
            assert caught.value.robodojo_failure['unobserved_peer_worlds'] == [0]
        else:
            assert 'unobserved_peer_worlds' not in caught.value.robodojo_failure
    finally:
        release.set()
        if fail_at == 2:
            assert finished.wait(3)


def test_startup_timeout_and_cleanup_kit_event_both_structured(tmp_path, monkeypatch):
    import robodojo_runtime.worker_lifecycle as lifecycle
    original_abort = lifecycle.SharedWorker._abort
    def abort_with_event(self, error):
        cleaned = original_abort(self, error)
        self._log_failure = 'RoboDojo log gate: Kit Error on stderr: secondary'
        return cleaned
    monkeypatch.setattr(lifecycle.SharedWorker, '_abort', abort_with_event)
    config = cfg(tmp_path, 'startup_hang')
    config['shared_world_initialization_timeout_s'] = 1.5
    with pytest.raises(KitLogGateError) as caught:
        SharedWorker(log_worker, config, 2)
    info = caught.value.robodojo_failure
    assert info['category'] == 'kit_log_gate' and info['kit_severity'] == 'error'
    assert info['secondary_failures'] == [{'phase': 'startup', 'category': 'initialization_timeout',
                                           'cleanup_status': 'completed'}]
    assert isinstance(caught.value.__cause__, TimeoutError)
    cloudpickle = pytest.importorskip('ray.cloudpickle')
    assert cloudpickle.loads(cloudpickle.dumps(caught.value)).robodojo_failure == info


def test_group_constructor_preserves_timeout_and_kit_metadata(monkeypatch):
    import robodojo_runtime.bridge as bridge
    from robodojo_runtime.failure import record_failure
    primary = record_failure(KitLogGateError('gate'), phase='startup', category='kit_log_gate',
                             state_invalid=True, cleanup_status='completed', kit_severity='error')
    primary.robodojo_failure['secondary_failures'] = [
        {'phase': 'startup', 'category': 'initialization_timeout', 'cleanup_status': 'completed'}]
    def fail(*args, **kwargs): raise primary
    monkeypatch.setattr(bridge, '_RemoteEnv', fail)
    with pytest.raises(KitLogGateError) as caught:
        bridge._SharedWorldGroup({}, 1, 1)
    assert caught.value.robodojo_failure['secondary_failures'] == [
        {'phase': 'startup', 'category': 'initialization_timeout', 'cleanup_status': 'completed'}]


def test_parallel_peer_kit_retains_its_own_secondary_timeout(monkeypatch):
    import threading
    import numpy as np
    from concurrent.futures import ALL_COMPLETED
    import robodojo_runtime.bridge as bridge
    from robodojo_runtime.failure import record_failure
    barrier = threading.Barrier(2)
    class World:
        def __init__(self, index): self.index = index
        def call(self, method, *args):
            barrier.wait(timeout=3)
            if self.index == 0:
                raise record_failure(RuntimeError('primary'), phase='step', category='worker_error',
                                     state_invalid=True, cleanup_status='completed')
            error = record_failure(KitLogGateError('peer'), phase='step', category='kit_log_gate',
                                   state_invalid=True, cleanup_status='completed', kit_severity='fatal')
            error.robodojo_failure['secondary_failures'] = [
                {'phase': 'first_observation', 'category': 'initialization_timeout', 'cleanup_status': 'completed'}]
            raise error
        def close(self, clear_cache): pass
    group = bridge._SharedWorldGroup.__new__(bridge._SharedWorldGroup)
    group.worlds = [World(0), World(1)]
    group.lanes_per_world = 1
    group.reset_concurrency = 2
    group._zero_delay_cold_capture_pending = False
    group._lock, group._close_lock = threading.Lock(), threading.Lock()
    group._failure_cleanup_error = group._failure_event_error = None
    original_wait = bridge.wait
    def all_done(fs, **kwargs):
        if kwargs.get('return_when') == bridge.FIRST_EXCEPTION:
            kwargs['return_when'] = ALL_COMPLETED
        return original_wait(fs, **kwargs)
    monkeypatch.setattr(bridge, 'wait', all_done)
    with pytest.raises(RuntimeError, match='primary') as caught:
        group.call('step', np.zeros((2, 1, 1)))
    info = caught.value.robodojo_failure
    assert info['secondary_kit_events'][0]['world_index'] == 1
    assert info['secondary_failures'] == [{'world_index': 1, 'phase': 'first_observation',
                                            'category': 'initialization_timeout', 'cleanup_status': 'completed'}]
    cloudpickle = pytest.importorskip('ray.cloudpickle')
    assert cloudpickle.loads(cloudpickle.dumps(caught.value)).robodojo_failure == info


@pytest.mark.parametrize('retention, limit', [('unknown', 65536), (True, 65536), ('rolling', 16383)])
def test_rolling_option_rejects_invalid_configs(tmp_path, retention, limit):
    with pytest.raises(ValueError, match='retention|rolling'):
        log_gate_config({'shared_world_log_monitor': {
            'directory': str(tmp_path), 'retention': retention, 'max_bytes': limit,
        }})


@pytest.mark.parametrize('operation', ['close', 'step', 'hang'])
def test_rolling_retention_supervised_rpc_after_multiple_rotations(tmp_path, operation):
    config = cfg(tmp_path, 'step_error_immediate')
    config['shared_world_log_monitor'].update(retention='rolling', max_bytes=16384)
    config['shared_world_timeouts']['call'] = 1
    worker = SharedWorker(log_worker, config, 2)
    try:
        for _ in range(300):
            assert worker.call('warning') == 'warning'
        if operation != 'close':
            expected = KitLogGateError if operation == 'step' else TimeoutError
            with pytest.raises(expected) as caught:
                worker.call(operation)
            failure = caught.value.robodojo_failure
            assert failure['category'] == ('kit_log_gate' if operation == 'step' else 'timeout')
            assert failure['state_invalid'] and failure['cleanup_status'] == 'completed'
            with pytest.raises(RuntimeError, match='closed'):
                worker.call('warning')
    finally:
        worker.close(False)
    directory, = tmp_path.glob('world-*')
    receipt = json.loads((directory / 'monitor.json').read_text())
    assert receipt['reader_alive'] is False and receipt['writer_alive'] is False
    assert receipt['closed_streams'] == ['stderr', 'stdout']
    assert receipt['retention'] == 'rolling' and receipt['full_raw_history_available'] is False
    assert receipt['severity_counts']['Warning'] == 300
    assert receipt['severity_counts']['Error'] == (operation == 'step')
    assert receipt['observed'] == receipt['counts'] == receipt['stored']
    assert not any(receipt['discarded'].values())
    assert sum(p.stat().st_size for p in directory.glob('*.tail.*')) <= 16384
    assert sum(receipt['observed'].values()) > 3 * 16384
    for name, info in receipt['retained_ranges'].items():
        assert info['end_offset'] == receipt['observed'][name]
        assert info['start_offset'] > 0
        assert info['previous_bytes'] + info['current_bytes'] == info['end_offset'] - info['start_offset']
        assert info['previous_bytes'] == (directory / f'{name}.tail.previous').stat().st_size
        assert info['current_bytes'] == (directory / f'{name}.tail.current').stat().st_size


def test_rolling_raw_tail_and_renderer_preserve_boundary_spanning_marker(tmp_path, monkeypatch):
    import struct
    import sys
    from robodojo_runtime.render_log_view import main
    from robodojo_runtime.world_log_gate import WorldLogGate
    gate = WorldLogGate(str(tmp_path), max_bytes=16384, retention='rolling')
    marker = _marker(gate, 1)
    noise = b'abc123\n' * 3000
    before = noise[:3 * 4096 - 7]
    suffix = b'warning after fence\n'
    try:
        os.write(gate._pipes['stdout'][1], before + marker + suffix)
        os.write(gate._pipes['stderr'][1], marker)
        gate.fence_child.settimeout(2)
        assert gate.fence_child.recv(8) == struct.pack('!Q', 1)
    finally:
        for _, writefd in gate._pipes.values():
            os.close(writefd)
        assert gate.finish(None) is None
    receipt = json.loads((gate.directory / 'monitor.json').read_text())
    start = receipt['retained_ranges']['stdout']['start_offset']
    previous = (gate.directory / 'stdout.tail.previous').read_bytes()
    current = (gate.directory / 'stdout.tail.current').read_bytes()
    assert start == 2 * 4096
    assert previous + current == (before + marker + suffix)[start:]
    assert previous.endswith(marker[:7]) and current.startswith(marker[7:])
    output = tmp_path / 'view'
    monkeypatch.setattr(sys, 'argv', ['render_log_view', str(gate.directory), str(output)])
    main()
    assert (output / 'stdout.log').read_bytes() == before[start:] + suffix
    view = json.loads((output / 'view.json').read_text())
    assert view['kind'] == 'derived_rolling_tail'
    assert view['streams']['stdout']['source_range'] == [start, len(before + marker + suffix)]


def test_rolling_split_error_blocks_fence_after_eviction(tmp_path):
    import socket
    import struct
    from robodojo_runtime.world_log_gate import WorldLogGate
    gate = WorldLogGate(str(tmp_path), max_bytes=16384, retention='rolling')
    out, err = gate._pipes['stdout'][1], gate._pipes['stderr'][1]
    try:
        gate.fence_child.settimeout(2)
        os.write(err, b'early message\n' * 1700 + b'2026-12-05T00:00:00Z [1ms] [Fa')
        os.write(out, _marker(gate, 1))
        os.write(err, _marker(gate, 1))
        assert gate.fence_child.recv(8) == struct.pack('!Q', 1)
        os.write(err, b'tal] [omni.kit] actual failure' + _marker(gate, 2))
        os.write(out, _marker(gate, 2))
        gate.fence_child.settimeout(.3)
        with pytest.raises(socket.timeout):
            gate.fence_child.recv(8)
        assert 'Kit Fatal' in gate.failure
    finally:
        os.close(out)
        os.close(err)
        assert 'Kit Fatal' in gate.finish(None)
    assert gate.severity_summary()['fatal'] == 1


def test_rolling_rotation_io_error_fails_closed(tmp_path, monkeypatch):
    import socket
    from robodojo_runtime.world_log_gate import WorldLogGate
    gate = WorldLogGate(str(tmp_path), max_bytes=16384, retention='rolling')
    replace = os.replace

    def fail_rotation(src, dst):
        if Path(dst).name == 'stdout.tail.previous':
            raise OSError('rotation storage fault')
        return replace(src, dst)

    monkeypatch.setattr(os, 'replace', fail_rotation)
    try:
        os.write(gate._pipes['stdout'][1], b'x\n' * 2100 + _marker(gate, 1))
        os.write(gate._pipes['stderr'][1], _marker(gate, 1))
        gate.fence_child.settimeout(.3)
        with pytest.raises(socket.timeout):
            gate.fence_child.recv(8)
    finally:
        for _, writefd in gate._pipes.values():
            os.close(writefd)
        assert 'rotation storage fault' in gate.finish(None)
    receipt = json.loads((gate.directory / 'monitor.json').read_text())
    assert not receipt['stream_integrity_complete']
    assert not receipt['full_raw_history_available']
    assert receipt['retained_ranges']['stdout']['end_offset'] == receipt['stored']['stdout'] == 4096
    assert (gate.directory / 'stdout.tail.current').stat().st_size == receipt['stored']['stdout']


def test_rolling_queue_gap_invalidates_only_affected_source_offsets(tmp_path, monkeypatch):
    import threading
    import robodojo_runtime.world_log_gate as module

    blocked, resume = threading.Event(), threading.Event()
    original_write = module._RollingStream.write

    def delayed_write(stream, data):
        if stream.path.name == 'stdout.tail.current' and not blocked.is_set():
            blocked.set()
            assert resume.wait(5)
        return original_write(stream, data)

    monkeypatch.setattr(module, '_QUEUE_CHUNKS', 2)
    monkeypatch.setattr(module._RollingStream, 'write', delayed_write)
    gate = module.WorldLogGate(str(tmp_path), max_bytes=16384, retention='rolling')
    try:
        os.write(gate._pipes['stdout'][1], b'begin\n')
        assert blocked.wait(2)
        # Pipe capacity and read size vary by kernel. Fill each queue slot
        # separately while the writer remains blocked, then inject the gap.
        for count in (1, 2):
            os.write(gate._pipes['stdout'][1], b'record\n')
            deadline = time.monotonic() + 2
            while gate._events.qsize() != count and time.monotonic() < deadline:
                time.sleep(.005)
            assert gate._events.qsize() == count
        os.write(gate._pipes['stdout'][1], b'dropped\n')
        deadline = time.monotonic() + 2
        while not gate.failure and time.monotonic() < deadline:
            time.sleep(.005)
        assert 'queue overflow' in gate.failure
        resume.set()
        deadline = time.monotonic() + 2
        while gate._events.qsize() and time.monotonic() < deadline:
            time.sleep(.005)
        os.write(gate._pipes['stdout'][1], b'after gap\n')
    finally:
        resume.set()
        for _, writefd in gate._pipes.values():
            os.close(writefd)
        assert 'queue overflow' in gate.finish(None)
    receipt = json.loads((gate.directory / 'monitor.json').read_text())
    assert not receipt['full_raw_history_available']
    missing = receipt['retained_ranges']['stdout']
    assert missing['start_offset'] is None and missing['end_offset'] is None
    assert 0 < missing['first_queue_gap_offset'] < receipt['observed']['stdout']
    assert receipt['retained_ranges']['stderr']['start_offset'] == 0
    assert (gate.directory / 'stdout.tail.current').read_bytes() == b'begin\nrecord\nrecord\nafter gap\n'
    import sys
    from robodojo_runtime.render_log_view import main
    output = tmp_path / 'view'
    monkeypatch.setattr(sys, 'argv', ['render_log_view', str(gate.directory), str(output)])
    main()
    rendered = json.loads((output / 'view.json').read_text())['streams']['stdout']
    assert rendered['source_range'] is None
    assert rendered['first_queue_gap_offset'] == len(b'begin\nrecord\nrecord\n')


def test_rolling_view_preserves_ambiguous_bytes_at_every_fence_cut(tmp_path):
    import hashlib
    from robodojo_runtime.render_log_view import render
    token = 'a' * 32
    marker = b'\x00RLG:' + token.encode() + b':00000123456789af\x00'
    record = b'next record\n'
    for cut in range(len(marker) + 1):
        suffix = marker[cut:]
        raw = suffix + record + marker
        previous = tmp_path / 'previous'
        current = tmp_path / 'current'
        previous.write_bytes(raw[:5])
        current.write_bytes(raw[5:])
        target = tmp_path / f'view-{cut}'
        info = render(current, target, token, chunk_size=3, previous=previous, truncated_start=True)
        assert target.read_bytes() == record
        assert info['removed_fence_markers'] == (2 if cut == 0 else 1)
        assert bytes.fromhex(info['possible_leading_fence_suffix_hex']) == (b'' if cut == 0 else suffix)
        assert info['raw_sha256'] == hashlib.sha256(raw).hexdigest()
        assert previous.read_bytes() + current.read_bytes() == raw

    # This ambiguous suffix could be binary application output. The viewer
    # preserves the exact bytes in its receipt; a known-start full view keeps them inline.
    current.write_bytes(b'af\x00' + record)
    partial = tmp_path / 'ambiguous'
    info = render(current, partial, token, truncated_start=True)
    assert bytes.fromhex(info['possible_leading_fence_suffix_hex']) == b'af\x00'
    assert partial.read_bytes() == record
    full = tmp_path / 'known'
    render(current, full, token)
    assert full.read_bytes() == current.read_bytes()


def test_rolling_view_recovers_confirmed_previous_after_current_creation_failure(tmp_path, monkeypatch):
    import sys
    from robodojo_runtime.render_log_view import main
    from robodojo_runtime.world_log_gate import WorldLogGate

    gate = WorldLogGate(str(tmp_path), max_bytes=16384, retention='rolling')
    opening = Path.open

    def deny_new_segment(path, mode='r', *args, **kwargs):
        if (path.name == 'stdout.tail.current' and mode == 'xb'
                and (path.parent / 'stdout.tail.previous').exists()):
            raise OSError('cannot create next segment')
        return opening(path, mode, *args, **kwargs)

    monkeypatch.setattr(Path, 'open', deny_new_segment)
    raw = b'line\n' * 1000
    try:
        os.write(gate._pipes['stdout'][1], raw)
    finally:
        for _, writefd in gate._pipes.values():
            os.close(writefd)
        assert 'cannot create next segment' in gate.finish(None)
    metadata_path = gate.directory / 'monitor.json'
    receipt = json.loads(metadata_path.read_text())
    assert not receipt['full_raw_history_available'] and not receipt['stream_integrity_complete']
    assert not (gate.directory / 'stdout.tail.current').exists()
    assert (gate.directory / 'stdout.tail.previous').read_bytes() == raw[:4096]
    output = tmp_path / 'view'
    monkeypatch.setattr(sys, 'argv', ['render_log_view', str(gate.directory), str(output)])
    main()
    assert (output / 'stdout.log').read_bytes() == raw[:4096]
    view = json.loads((output / 'view.json').read_text())
    assert view['source_monitor_failed'] and not view['source_stream_integrity_complete']
    assert not view['full_raw_history_available']
    assert view['streams']['stdout']['source_range'] == [0, 4096]
    assert view['streams']['stdout']['absent_zero_byte_current']
    assert (gate.directory / 'stdout.tail.previous').read_bytes() == raw[:4096]

    # The exemption applies only to an absent zero-byte segment.
    receipt['retained_ranges']['stdout']['current_bytes'] = 1
    metadata_path.write_text(json.dumps(receipt))
    invalid = tmp_path / 'invalid'
    monkeypatch.setattr(sys, 'argv', ['render_log_view', str(gate.directory), str(invalid)])
    with pytest.raises(FileNotFoundError):
        main()
    assert not invalid.exists()

    receipt['retained_ranges'] = None
    metadata_path.write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match='lacks finalized ranges'):
        main()
    assert not invalid.exists()


@pytest.mark.parametrize('retention, filename', [('full', 'stdout.log'), ('rolling', 'stdout.tail.current')])
def test_partial_write_then_error_reports_confirmed_stream_bytes(tmp_path, monkeypatch, retention, filename):
    from robodojo_runtime.world_log_gate import WorldLogGate

    class PartialFile:
        def __init__(self, file):
            self.file = file
            self.first = True

        def write(self, data):
            if self.first:
                self.first = False
                return self.file.write(data[:3])
            raise OSError('injected after confirmed short write')

        def close(self):
            self.file.close()

    opening = Path.open
    def partial_file(path, mode='r', *args, **kwargs):
        file = opening(path, mode, *args, **kwargs)
        return PartialFile(file) if path.name == filename and mode == 'xb' else file

    monkeypatch.setattr(Path, 'open', partial_file)
    gate = WorldLogGate(str(tmp_path), max_bytes=16384, retention=retention)
    try:
        os.write(gate._pipes['stdout'][1], b'record\n')
    finally:
        for _, writefd in gate._pipes.values():
            os.close(writefd)
        assert 'injected after confirmed short write' in gate.finish(None)
    receipt = json.loads((gate.directory / 'monitor.json').read_text())
    assert receipt['observed']['stdout'] == receipt['counts']['stdout'] == 7
    assert receipt['stored']['stdout'] == 3
    assert (gate.directory / filename).read_bytes() == b'rec'
    assert not receipt['stream_integrity_complete']
    if retention == 'rolling':
        assert receipt['retained_ranges']['stdout']['end_offset'] == 3
        assert not receipt['full_raw_history_available']


def test_ignored_error_substrings_allow_configured_nonfatal_errors_only(tmp_path):
    from robodojo_runtime.world_log_gate import WorldLogGate
    cfg = log_gate_config({
        'shared_world_log_monitor': {
            'directory': str(tmp_path),
            'ignored_error_substrings': ['Non-GPU-compatible convex mesh', 'Unable to find SdrShaderNode'],
        }
    })
    assert cfg['ignored_error_substrings'] == ('Non-GPU-compatible convex mesh', 'Unable to find SdrShaderNode')
    with pytest.raises(ValueError, match='ignored_error_substrings'):
        log_gate_config({'shared_world_log_monitor': {'directory': str(tmp_path), 'ignored_error_substrings': 'bad'}})
    with pytest.raises(ValueError, match='ignored_error_substrings'):
        log_gate_config({'shared_world_log_monitor': {'directory': str(tmp_path), 'ignored_error_substrings': ['']}})

    gate = WorldLogGate(tmp_path, ignored_error_substrings=cfg['ignored_error_substrings'])
    benign = b'2026-12-09T04:05:25Z [1,000ms] [Error] [omni.physx.plugin] PhysX error: Non-GPU-compatible convex mesh is not able to collide with particle system.\n'
    os.write(gate._pipes['stdout'][1], benign)
    for _, writefd in gate._pipes.values():
        os.close(writefd)
    failure = gate.finish(os.getpid())
    assert failure is None
    receipt = json.loads((gate.directory / 'monitor.json').read_text())
    assert receipt['severity_counts']['Error'] == 1
    assert receipt['ignored_error_counts']['Non-GPU-compatible convex mesh'] == 1

    # Fatal lines are NEVER ignored even if substring matches.
    gate2 = WorldLogGate(tmp_path, ignored_error_substrings=('Non-GPU-compatible convex mesh',))
    fatal = b'2026-12-09T04:05:25Z [1,000ms] [Fatal] [omni.physx.plugin] Non-GPU-compatible convex mesh\n'
    os.write(gate2._pipes['stdout'][1], fatal)
    for _, writefd in gate2._pipes.values():
        os.close(writefd)
    failure2 = gate2.finish(os.getpid())
    assert failure2 is not None and 'Kit Fatal' in failure2

    # Unmatched Error lines still fail closed.
    gate3 = WorldLogGate(tmp_path, ignored_error_substrings=('Non-GPU-compatible convex mesh',))
    real_err = b'2026-12-09T04:05:25Z [1,000ms] [Error] [omni.physx.plugin] CUDA error 700\n'
    os.write(gate3._pipes['stdout'][1], real_err)
    for _, writefd in gate3._pipes.values():
        os.close(writefd)
    failure3 = gate3.finish(os.getpid())
    assert failure3 is not None and 'CUDA error 700' in failure3
