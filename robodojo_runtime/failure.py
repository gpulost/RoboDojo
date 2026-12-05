"""Failure metadata without replacing the exception types exposed by the bridge.

This metadata never asserts that a Kit message was absent: Kit's structured
severity stream is not connected to the supervisor.  Exception tracebacks stay
on the existing error path and are not copied into this metadata.
"""

import logging

logger = logging.getLogger(__name__)


def record_failure(error, *, phase, category, state_invalid, cleanup_status):
    """Attach bounded, non-sensitive fields while preserving the original error."""
    info = {
        "phase": phase,
        "category": category,
        "state_invalid": state_invalid,
        "cleanup_status": cleanup_status,
        "kit_severity": "unknown",
    }
    error.robodojo_failure = info
    logger.error("RoboDojo operation failed: phase=%s category=%s state_invalid=%s cleanup=%s kit_severity=unknown",
                 phase, category, state_invalid, cleanup_status)
    return error


def failure_category(error):
    if isinstance(error, TimeoutError):
        return "timeout"
    if isinstance(error, (EOFError, OSError)):
        return "worker_disconnected"
    return "worker_error"
