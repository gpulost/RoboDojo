"""Narrow detection and bounded retry for transient camera readiness."""

import time


def read_replicator_annotator(read, *, device, camera, annotator, not_ready):
    """Translate only Replicator's known missing overscan metadata failure."""
    try:
        return read(device=device)
    except TypeError as error:
        frame = error.__traceback__
        while frame is not None and frame.tb_next is not None:
            frame = frame.tb_next
        code = frame.tb_frame.f_code if frame is not None else None
        path = code.co_filename.replace('\\', '/') if code else ''
        if (str(error) == "unsupported operand type(s) for -: 'NoneType' and 'NoneType'"
                and code is not None and code.co_name == '_resize_data_for_overscan'
                and '/omni/replicator/core/scripts/utils/annotator_utils.py' in path):
            raise not_ready(f"Camera {camera}: annotator {annotator} overscan metadata is not ready") from error
        raise


def retry_candidate_observation(read, render, not_ready, *, attempts=20, timeout_s=30):
    """Retry only an explicitly unready observation without stepping physics."""
    deadline = time.monotonic() + timeout_s
    for attempt in range(attempts):
        try:
            return read()
        except not_ready as error:
            if attempt + 1 == attempts or time.monotonic() >= deadline:
                raise RuntimeError(f"Candidate camera was not ready after {attempt + 1} attempts: {error}") from error
            render()
