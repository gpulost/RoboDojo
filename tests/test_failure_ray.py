"""Optional CPU-only Ray transport check; no simulator or GPU is required."""

import pytest
import tempfile

ray = pytest.importorskip("ray")


@ray.remote
class _FailingActor:
    def fail(self):
        from robodojo_runtime.failure import record_failure

        error = TimeoutError("injected timeout")
        record_failure(error, phase="first_observation", category="cold_capture_timeout",
                       state_invalid=True, cleanup_status="completed")
        raise error

    def fail_with_secondary_events(self):
        import threading
        from robodojo_runtime.bridge import _SharedWorldGroup
        from robodojo_runtime.failure import record_failure
        from robodojo_runtime.worker_lifecycle import KitLogGateError

        primary = record_failure(RuntimeError('original worker failure'), phase='step', category='worker_error',
                                 state_invalid=True, cleanup_status='completed')
        primary.robodojo_failure['secondary_kit_events'] = [{
            'category': 'kit_log_gate', 'world_index': None, 'phase': 'close',
            'kit_severity': 'error', 'cleanup_status': 'completed'}]
        peer = record_failure(KitLogGateError('peer'), phase='close', category='kit_log_gate',
                              state_invalid=True, cleanup_status='failed', kit_severity='fatal')
        class Remote:
            def close(self, clear_cache):
                raise peer
        group = _SharedWorldGroup.__new__(_SharedWorldGroup)
        group.worlds = [Remote()]
        group._close_lock = threading.Lock()
        group._failure_cleanup_error = None
        group._record_group_failure(primary, 'step')
        raise primary

    def fail_gate_and_timeout(self):
        from robodojo_runtime.failure import record_failure
        from robodojo_runtime.worker_lifecycle import KitLogGateError
        error = record_failure(KitLogGateError('gate'), phase='startup', category='kit_log_gate',
                               state_invalid=True, cleanup_status='completed', kit_severity='error')
        error.robodojo_failure['secondary_failures'] = [
            {'phase': 'startup', 'category': 'initialization_timeout', 'cleanup_status': 'completed'}]
        raise error from TimeoutError('injected initialization deadline')

    def fail_simultaneously(self):
        import threading
        import numpy as np
        from robodojo_runtime.bridge import _SharedWorldGroup
        from robodojo_runtime.failure import record_failure
        from robodojo_runtime.worker_lifecycle import KitLogGateError
        barrier = threading.Barrier(2)
        class World:
            def __init__(self, severity): self.severity = severity
            def call(self, method, *args):
                barrier.wait(timeout=3)
                error = record_failure(KitLogGateError(self.severity), phase='step', category='kit_log_gate',
                                       state_invalid=True, cleanup_status='completed', kit_severity=self.severity)
                error.robodojo_failure['secondary_failures'] = [
                    {'phase': 'first_observation', 'category': 'initialization_timeout', 'cleanup_status': 'completed'}]
                raise error
            def close(self, clear_cache): pass
        group = _SharedWorldGroup.__new__(_SharedWorldGroup)
        group.worlds = [World('error'), World('fatal')]
        group.lanes_per_world = 1
        group.reset_concurrency = 2
        group._zero_delay_cold_capture_pending = False
        group._lock, group._close_lock = threading.Lock(), threading.Lock()
        group._failure_cleanup_error = group._failure_event_error = None
        group.call('step', np.zeros((2, 1, 1)))


def test_ray_actor_error_keeps_original_type_and_failure_metadata(tmp_path):
    with tempfile.TemporaryDirectory(prefix="rd-ray-", dir="/tmp") as root:
        ray.init(num_cpus=1, include_dashboard=False, _temp_dir=root, logging_level="ERROR")
        try:
            actor = _FailingActor.remote()
            with pytest.raises(ray.exceptions.RayTaskError) as caught:
                ray.get(actor.fail.remote())
            cause = caught.value.cause
            assert isinstance(cause, TimeoutError)
            assert cause.robodojo_failure == {
                "phase": "first_observation", "category": "cold_capture_timeout",
                "state_invalid": True, "cleanup_status": "completed", "kit_severity": "unknown",
            }
            with pytest.raises(ray.exceptions.RayTaskError) as secondary:
                ray.get(actor.fail_with_secondary_events.remote())
            cause = secondary.value.cause
            assert str(cause) == 'original worker failure'
            assert cause.robodojo_failure['category'] == 'worker_error'
            assert cause.robodojo_failure['cleanup_status'] == 'failed'
            assert [(e['world_index'], e['kit_severity'], e['cleanup_status'])
                    for e in cause.robodojo_failure['secondary_kit_events']] == [
                        (None, 'error', 'completed'), (0, 'fatal', 'failed')]
            with pytest.raises(ray.exceptions.RayTaskError) as simultaneous:
                ray.get(actor.fail_simultaneously.remote())
            info = simultaneous.value.cause.robodojo_failure
            assert info['category'] == 'kit_log_gate'
            assert len(info['secondary_kit_events']) == 1
            assert {info['kit_severity'], info['secondary_kit_events'][0]['kit_severity']} == {'error', 'fatal'}
            assert info['secondary_kit_events'][0]['world_index'] in (0, 1)
            assert {item['world_index'] for item in info['secondary_failures']} == {0, 1}
            assert all(item['category'] == 'initialization_timeout' for item in info['secondary_failures'])
            with pytest.raises(ray.exceptions.RayTaskError) as combined:
                ray.get(actor.fail_gate_and_timeout.remote())
            info = combined.value.cause.robodojo_failure
            assert info['category'] == 'kit_log_gate' and info['kit_severity'] == 'error'
            assert info['secondary_failures'] == [
                {'phase': 'startup', 'category': 'initialization_timeout', 'cleanup_status': 'completed'}]
        finally:
            ray.shutdown()
