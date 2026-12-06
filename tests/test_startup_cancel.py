"""Exercise the startup safe point with a real supervisor and a CPU AppLauncher."""

import json
import os
import select
import signal
import socket
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from robodojo_runtime import bridge
from robodojo_runtime.worker_lifecycle import KitLogGateError, SharedWorker, _FencedFramedSocket


def launch_worker(channel, config, n_envs):
    mode = config["test_mode"]
    events = Path(config["save_dir"]) / "events"

    def record(event):
        with events.open("a") as stream:
            print(event, file=stream)

    def fault():
        os.write(2, b"2026-01-01T00:00:00Z [1ms] [Error] [cpu.test] original launch error\n")

    class App:
        def is_exiting(self):
            return mode == "already_exiting"

        def close(self, *, wait_for_replicator):
            assert threading.current_thread() is threading.main_thread() and not wait_for_replicator
            record("app close")
            if mode == "stalled_close":
                time.sleep(30)
            if mode == "close_error":
                raise EOFError("failed to close Kit")

    class Launcher:
        @staticmethod
        def add_app_launcher_args(parser):
            pass

        def __init__(self, args):
            record("launcher")
            signal.signal(signal.SIGTERM, lambda *args: record("launcher SIGTERM"))
            self.app = App()
            if mode == "after_check":
                return
            fault()
            poller = select.poll()
            poller.register(channel.socket, select.POLLRDHUP | select.POLLHUP)
            assert poller.poll(4000)
            if mode == "stalled_launch":
                time.sleep(30)

    def build(args):
        record("scene config")
        if mode == "after_check":
            fault()
        time.sleep(30)

    # The real child runs the shared World constructor and actual cancellation
    # and exception paths; only simulator / device dependencies are replaced.
    with patch.dict(sys.modules, {"isaaclab.app": SimpleNamespace(AppLauncher=Launcher),
                                  "src.collect_client.collect_env": SimpleNamespace(create_collect_env=None)}), \
            patch.object(bridge, "_build_env_cfg", build), patch.object(bridge, "bind_shared_gpu"), \
            patch("robodojo_runtime.isaac_mdl_cache.install_mdl_cache"), \
            patch("robodojo_runtime.arena_exec_audit.verify_exec_allocator"):
        bridge._worker(channel, config, n_envs)


@pytest.mark.parametrize("mode,first,enabled,expected,clean", [
    ("cancel", True, True, ["launcher", "app close"], True),
    ("already_exiting", True, True, ["launcher"], False),
    ("stalled_close", True, True, ["launcher", "app close"], False),
    ("close_error", True, True, ["launcher", "app close"], False),
    ("stalled_launch", True, True, ["launcher", "launcher SIGTERM"], False),
    ("after_check", True, True, ["launcher", "scene config", "launcher SIGTERM"], False),
    ("cancel", False, True, ["launcher", "scene config", "launcher SIGTERM"], False),
    ("cancel", True, False, ["launcher", "scene config", "launcher SIGTERM"], False),
])
def test_cancel_only_first_enabled_launch(tmp_path, mode, first, enabled, expected, clean):
    config = {"task_name": "test", "source_root": str(tmp_path), "save_dir": str(tmp_path),
              "shared_world": True, "shared_world_reset_mode": "reset_dr_fast", "test_mode": mode,
              "_cancel_initial_launch": first, "shared_world_startup_retry": enabled,
              "shared_world_log_monitor": {"directory": str(tmp_path), "retention": "rolling",
                                           "graceful_teardown_s": 0.6}}
    with pytest.raises(KitLogGateError, match="original launch error") as caught:
        SharedWorker(launch_worker, config, 2)
    assert (tmp_path / "events").read_text().splitlines() == expected
    failure = caught.value.robodojo_failure
    assert failure["phase"] == "startup" and failure["state_invalid"]
    assert failure["cleanup_status"] == ("completed" if clean else "failed")
    assert failure["recognized_kit_severity_counts"]["error"] == 1
    monitor = json.loads(next(tmp_path.glob("world-*/monitor.json")).read_text())
    assert monitor["closed_streams"] == ["stderr", "stdout"]
    assert (monitor["supervisor_cleanup_failure"] is None) is clean


def test_check_does_not_consume_rpc_or_change_timeout():
    worker, caller = socket.socketpair()
    with worker, caller:
        worker.settimeout(19)
        caller.sendall(b"queued")
        channel = _FencedFramedSocket(worker, None, None, 2)
        assert not channel.startup_rpc_closed()
        assert worker.gettimeout() == 19 and worker.recv(6) == b"queued"
        with worker.dup() as supervisor:
            supervisor.shutdown(socket.SHUT_RDWR)
        assert channel.startup_rpc_closed() and channel.startup_rpc_closed()
