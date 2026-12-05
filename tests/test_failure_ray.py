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
        finally:
            ray.shutdown()
