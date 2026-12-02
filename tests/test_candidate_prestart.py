"""CPU contracts for the opt-in single-use standby candidate."""
import time
from types import SimpleNamespace
import os
import pytest
from robodojo_runtime import shared_world
from robodojo_runtime.candidate_prestart import PrestartedCandidate
from robodojo_runtime.worker_lifecycle import FramedSocket


def _fake_child_ok(sock, config, gpu, n_envs, parent_pid):
    with sock:
        conn = FramedSocket(sock)
        conn.send(('ready', None))
        layouts, seeds = conn.recv()
        conn.send(('ok', (layouts, seeds)))


def _fake_child_failure(sock, config, gpu, n_envs, parent_pid):
    with sock:
        FramedSocket(sock).send(('prestart_error', 'intentional'))


def _fake_child_wait(sock, config, gpu, n_envs, parent_pid):
    with sock:
        time.sleep(30)


def _assert_reaped(pid):
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)


def test_real_spawn_request_and_reap(monkeypatch):
    import robodojo_runtime.candidate_prestart as module
    monkeypatch.setattr(module, '_worker', _fake_child_ok)
    candidate = PrestartedCandidate({}, None, 1)
    pid = candidate._process.pid
    assert candidate.run(['layout'], [13], time.monotonic()+10) == ('ok', (['layout'], [13]))
    _assert_reaped(pid)


def test_real_spawn_failure_falls_back_and_reaps(monkeypatch):
    import robodojo_runtime.candidate_prestart as module
    monkeypatch.setattr(module, '_worker', _fake_child_failure)
    candidate = PrestartedCandidate({}, None, 1)
    pid = candidate._process.pid
    assert candidate.run(['layout'], [13], time.monotonic()+10) is None
    _assert_reaped(pid)


def test_real_spawn_timeout_and_unused_cleanup(monkeypatch):
    import robodojo_runtime.candidate_prestart as module
    monkeypatch.setattr(module, '_worker', _fake_child_wait)
    candidate = PrestartedCandidate({}, None, 1)
    pid = candidate._process.pid
    assert candidate.run(['layout'], [13], time.monotonic()+0.5) is None
    _assert_reaped(pid)
    standby = PrestartedCandidate({}, None, 1)
    pid = standby._process.pid
    standby.close()
    _assert_reaped(pid)


class Standby:
    def __init__(self, outcome): self.outcome = outcome; self.calls = []
    def run(self, layouts, seeds, deadline):
        self.calls.append((layouts, seeds, deadline))
        return self.outcome
    def close(self): self.closed = True


def test_ready_candidate_and_fallback_keep_reset_inputs(monkeypatch):
    calls = []
    monkeypatch.setattr(shared_world, '_prepare_candidate_once',
                        lambda config, layouts, seeds, gpu, deadline: (calls.append((layouts, seeds)) or ('ok', 'fresh')))
    standby = Standby(('ok', 'warm'))
    assert shared_world._prepare_candidate({}, ['layout'], [42], 'gpu', deadline=time.monotonic()+10, prestarted=standby) == 'warm'
    assert not calls and standby.calls[0][:2] == (['layout'], [42])
    standby = Standby(None)
    assert shared_world._prepare_candidate({}, ['layout'], [42], 'gpu', deadline=time.monotonic()+10, prestarted=standby) == 'fresh'
    assert calls == [(['layout'], [42])]


def test_camera_retry_uses_fresh_candidate(monkeypatch):
    calls = []
    monkeypatch.setattr(shared_world, '_prepare_candidate_once',
                        lambda *args: (calls.append(args) or ('ok', 'recovered')))
    assert shared_world._prepare_candidate({}, [1], [2], None, deadline=time.monotonic()+10,
                                           prestarted=Standby(('camera_timeout', 'timeout'))) == 'recovered'
    assert len(calls) == 1


def test_deadline_closes_unused_standby():
    standby = Standby(('ok', 'unused'))
    with pytest.raises(TimeoutError):
        shared_world._prepare_candidate({}, [1], [2], None, deadline=time.monotonic()-1, prestarted=standby)
    assert standby.closed


class Connection:
    def __init__(self, replies): self.replies = iter(replies); self.sent = []
    def recv(self, deadline): return next(self.replies)
    def send(self, data, deadline): self.sent.append(data)


def fake_candidate(replies, reap_result=(0, False)):
    candidate = object.__new__(PrestartedCandidate)
    candidate._used = False
    candidate._pidfd = 123
    candidate._process = SimpleNamespace(pid=42)
    candidate._connection = Connection(replies)
    calls = []
    def reap(**kwargs):
        calls.append(kwargs); candidate._pidfd = None; return reap_result
    candidate._reap = reap
    return candidate, calls


def test_single_use_protocol_and_cleanup():
    candidate, calls = fake_candidate([('ready', None), ('ok', [3])])
    assert candidate.run(['layout'], [5], time.monotonic()+10) == ('ok', [3])
    assert candidate._connection.sent == [(['layout'], [5])]
    assert calls == [{'received': True, 'status': 'ok'}]
    with pytest.raises(RuntimeError, match='single-use'):
        candidate.run([], [], time.monotonic()+10)


def test_prestart_failure_falls_back_before_request_only():
    candidate, calls = fake_candidate([('prestart_error', 'failed')])
    assert candidate.run(['layout'], [5], time.monotonic()+10) is None
    assert not candidate._connection.sent
    assert calls == [{'received': False}]


def test_bad_cleanup_is_not_silently_accepted():
    candidate, _ = fake_candidate([('ready', None), ('ok', [3])], (1, False))
    with pytest.raises(RuntimeError, match='cleanup failed'):
        candidate.run(['layout'], [5], time.monotonic()+10)


def test_request_failure_is_a_candidate_cleanup_error():
    class Broken(Standby):
        def run(self, *args):
            raise RuntimeError('lost after request')
    with pytest.raises(shared_world._CandidateCleanupError):
        shared_world._prepare_candidate({}, [1], [2], None, deadline=time.monotonic()+10,
                                        prestarted=Broken(None))
