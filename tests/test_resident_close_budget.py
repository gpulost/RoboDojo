"""Verify close deadlines, process exit status and simultaneous callers without Isaac."""
import logging
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from robodojo_runtime.worker_lifecycle import SharedWorker, shared_timeouts


@pytest.mark.parametrize(("mode", "override", "expected"), [
    ("standard", {}, (15, 15)), ("zero_delay", {}, (15, 90)),
    ("zero_delay", {"close": 3.5}, (3.5, 3.5)),
    ("standard", {"close_exit": 11}, (15, 11)),
    ("zero_delay", {"close_exit": .5}, (15, .5)),
    ("zero_delay", {"close": 2, "close_exit": 4}, (2, 4)),
])
def test_resident_budgets(mode, override, expected):
    timeouts = shared_timeouts({"shared_world_capture_mode": mode, "shared_world_timeouts": override})
    assert (timeouts["close"], timeouts["close_exit"]) == expected


@pytest.mark.parametrize("invalid", [False, 0, -1, "90", float("nan"), float("inf")])
def test_invalid_exit_budget(invalid):
    with pytest.raises(ValueError, match="close_exit"):
        shared_timeouts({"shared_world_timeouts": {"close_exit": invalid}})


def _timed_worker(connection, config, _lanes):
    here = Path(config["directory"])
    (here / "live-pid").write_text(str(os.getpid()))
    connection.send((True, None))
    method, args = connection.recv()[:2]
    assert method == "close"
    if config["mode"] == "before_ack":
        time.sleep(30)
    connection.send((True, None))
    # The test authorizes the exit only after both close calls start.
    while not (here / "release").exists():
        time.sleep(.005)
    time.sleep(config["delay"])
    if config["mode"] == "nonzero":
        os._exit(23)
    (here / "closed").touch()


@pytest.mark.parametrize(("mode", "delay", "close", "close_exit"), [
    ("clean", .02, .4, 1.5), ("late", .4, .15, 1.5),
    ("hang", 30, .4, .2), ("before_ack", 0, .2, 1.5),
    ("nonzero", .01, .4, 1.5),
])
def test_simultaneous_close(tmp_path, monkeypatch, caplog, mode, delay, close, close_exit):
    if mode == "late":
        # Distinguish close + close_exit from the former two ACK budgets.
        monkeypatch.setattr("robodojo_runtime.worker_lifecycle._SUPERVISOR_GRACE", .03)
    worker = SharedWorker(_timed_worker, {
        "directory": str(tmp_path), "mode": mode, "delay": delay,
        "shared_world_timeouts": {"close": close, "close_exit": close_exit},
    }, 1)
    wait_owner = threading.Event()
    # Observe both callers before proceeding, independently of CPU scheduling.
    # Pause the first closer before starting its ACK and graceful-exit deadlines.
    both_entered = threading.Event()
    original = worker._close_owned

    def gated(clear_cache, busy):
        future = worker._closing_result
        get_error = future.exception

        def waiting(timeout=None):
            both_entered.set()
            return get_error(timeout)

        monkeypatch.setattr(future, "exception", waiting)
        wait_owner.set()
        assert both_entered.wait(5)
        return original(clear_cache, busy)

    monkeypatch.setattr(worker, "_close_owned", gated)
    with caplog.at_level(logging.INFO, logger="robodojo_runtime.worker_lifecycle"), ThreadPoolExecutor(2) as pool:
        first = pool.submit(worker.close, False)
        assert wait_owner.wait(5)
        second = pool.submit(worker.close, False)
        assert both_entered.wait(5)
        (tmp_path / "release").touch()
        for f in (first, second):
            if mode in {"clean", "late"}:
                assert f.result(timeout=5) is None
            elif mode == "nonzero":
                with pytest.raises(RuntimeError, match="exited with code 23"):
                    f.result(timeout=5)
            else:
                with pytest.raises(TimeoutError, match="Timed out closing") as error:
                    f.result(timeout=5)
                assert ("after close acknowledgement" in str(error.value.__cause__)) == (mode == "hang")
    success = mode in {"clean", "late"}
    assert (tmp_path / "closed").exists() == success
    assert worker._done.is_set()
    logs = [r.getMessage() for r in caplog.records if "graceful_exit_s=" in r.getMessage()]
    assert len(logs) == int(success)
    if success:
        m = re.search(r"pid=(\d+) graceful_exit_s=([\d.]+) budget_s=([\d.]+)", logs[0])
        assert int(m[1]) == int((tmp_path / "live-pid").read_text())
        assert delay - .005 <= float(m[2]) <= close_exit
        assert float(m[3]) == close_exit
    worker.close(False)  # Idempotent once owned resources have been reaped.
