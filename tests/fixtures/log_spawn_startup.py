"""Run as a subprocess: emit a Kit-shaped event during the live child's spawn import."""
import multiprocessing
import os
import sys
import time

if multiprocessing.current_process().name.count(':'):
    os.write(2, b'2026-12-05T00:00:00Z [1ms] [Error] [omni.spawn] earliest spawn import\n')


def worker(channel, config, lanes):
    channel.send((True, None))
    time.sleep(5)


if __name__ == '__main__':
    from robodojo_runtime.worker_lifecycle import KitLogGateError, SharedWorker
    try:
        SharedWorker(worker, {'shared_world_log_monitor': {'directory': sys.argv[1]},
                              'shared_world_timeouts': {'startup': 6}}, 1)
    except KitLogGateError as error:
        assert 'earliest spawn import' in str(error)
        assert error.robodojo_failure['category'] == 'kit_log_gate'
        print('EARLY_EVENT_CAUGHT')
    else:
        raise AssertionError('spawn error was missed')
