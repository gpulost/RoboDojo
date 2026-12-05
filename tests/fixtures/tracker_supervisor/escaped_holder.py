"""Prove an escaped descendant is reported, not silently called reaped."""
import os
import signal
import subprocess
import sys
import tempfile
import time
from multiprocessing import resource_tracker

import robodojo_runtime.worker_lifecycle as lifecycle

original = lifecycle.WorldLogGate.__init__


def replace(self, *args, **kwargs):
    tracker = resource_tracker._resource_tracker
    if tracker._fd is not None and tracker._pid is None:
        os.close(tracker._fd)
        tracker._fd = None
    original(self, *args, **kwargs)


lifecycle.WorldLogGate.__init__ = replace


def worker(channel, config, n_envs):
    fd = resource_tracker.getfd()
    child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'],
                             pass_fds=(fd,), start_new_session=True,
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    with open(config['pidfile'], 'w') as file:
        file.write(str(child.pid))
    channel.send((True, None))
    while True:
        method, *_ = channel.recv()
        channel.send((True, method))
        if method == 'close':
            return


if __name__ == '__main__':
    with tempfile.TemporaryDirectory() as directory:
        worker = lifecycle.SharedWorker(
            worker, {'pidfile': directory + '/escaped.pid',
                     'shared_world_log_monitor': {'directory': directory},
                     'shared_world_timeouts': {'startup': 8, 'close': 8}}, 1)
        with open(directory + '/escaped.pid') as file:
            pid = int(file.read())
        pidfd = lifecycle.open_pidfd(pid)
        try:
            start = time.monotonic()
            try:
                worker.close(False)
            except Exception as error:
                print('fail_closed', type(error).__name__, str(error),
                      'elapsed_s', round(time.monotonic() - start, 2), flush=True)
            else:
                raise AssertionError('escaped descendant was incorrectly reported as clean')
            alive = not lifecycle.wait([pidfd], timeout=0)
            assert alive, 'fixture child ended before testing cleanup boundary'
            print('escaped_child_alive_after_failure', alive, flush=True)
        finally:
            # Fixture-only cleanup, addressed by the pidfd opened before the
            # failure. Production does not claim to have killed this process.
            lifecycle._signal_pidfd(pidfd, signal.SIGKILL)
            assert lifecycle.wait([pidfd], timeout=3), 'fixture child did not exit'
            os.close(pidfd)
            print('fixture_child_cleanup_completed', True, flush=True)
