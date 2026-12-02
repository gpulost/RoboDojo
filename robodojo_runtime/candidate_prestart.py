"""Opt-in, single-use candidate Kit prestart; the scene is built only on request."""
import argparse
import logging
import multiprocessing
import os
from pathlib import Path
import socket
import sys
import time
import traceback

from robodojo_runtime import assets_root, source_root
from robodojo_runtime.gpu_binding import bind_shared_gpu
from robodojo_runtime.worker_lifecycle import FramedSocket, _guard_parent_death, finish_candidate, open_pidfd, shared_timeouts

log = logging.getLogger(__name__)


def _launch_app(config, gpu, n_envs):
    root = Path(config['source_root']).expanduser().resolve() if config.get('source_root') else source_root()
    os.environ['ROBODOJO_SOURCE_ROOT'] = str(root)
    os.environ['ROBODOJO_ROOT'] = str(root)
    os.environ['ROBODOJO_ASSETS_ROOT'] = str(assets_root())
    sys.path.insert(0, str(root))
    bind_shared_gpu(gpu)
    from isaaclab.app import AppLauncher
    parser = argparse.ArgumentParser()
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args([])
    args.headless = config.get('headless', True)
    args.enable_cameras = True
    args.device = config.get('device', 'cuda:0')
    args.kit_args = config.get('kit_args', '') + (
        ' --enable isaacsim.replicator.behavior --enable isaacsim.sensors.camera'
        ' --/renderer/activeGpu=0 --/renderer/gpuEnumeration/glInterop/enabled=false'
    )
    args.task = config['task_name']
    args.env_cfg_type = config.get('env_cfg_type', 'arx_x5')
    args.num_envs = n_envs
    args.cuda_device = config.get('cuda_device', 0)
    args.save_dir = config.get('save_dir', os.getcwd())
    args.multi_gpu = False
    args.fast_shutdown = True
    return AppLauncher(args).app


def _worker(sock, config, gpu, n_envs, parent_pid):
    with sock:
        _guard_parent_death(parent_pid)
        conn = FramedSocket(sock)
        app = None
        try:
            from robodojo_runtime.arena_exec_audit import verify_exec_allocator
            verify_exec_allocator('candidate')
            app = _launch_app(config, gpu, n_envs)
            conn.send(('ready', None))
            request = conn.recv()
            if request is None:
                app.close(wait_for_replicator=False)
                app = None
                return
            layouts, seeds = request
            from robodojo_runtime.shared_world import _candidate_worker
            # NativeEnv takes ownership and uses the unchanged settle/export path.
            _candidate_worker(conn, config, layouts, seeds, gpu, prestarted_app=app)
            app = None
        except BaseException:
            try:
                conn.send(('prestart_error', traceback.format_exc()))
            except (OSError, EOFError):
                pass
            raise
        finally:
            if app is not None:
                app.close(wait_for_replicator=False)


class PrestartedCandidate:
    def __init__(self, config, gpu, n_envs):
        self._config = config
        self._parent, child = socket.socketpair()
        self._process = multiprocessing.get_context('spawn').Process(
            target=_worker, args=(child, config, gpu, n_envs, os.getpid()))
        self._pidfd = None
        self._used = False
        try:
            self._process.start()
            child.close()
            self._pidfd = open_pidfd(self._process.pid)
        except BaseException:
            child.close()
            self._parent.close()
            if self._process.is_alive():
                self._process.terminate()
                self._process.join()
            raise
        self._connection = FramedSocket(self._parent)
        log.warning('candidate prestart started pid=%s', self._process.pid)

    def run(self, layouts, seeds, deadline):
        """Return None only when startup failed before any request was sent."""
        if self._used:
            raise RuntimeError('prestarted candidate is single-use')
        self._used = True
        wait_started = time.monotonic()
        try:
            try:
                status, detail = self._connection.recv(min(deadline, time.monotonic() + 30))
                if status != 'ready':
                    raise RuntimeError(f'candidate prestart failed: {detail}')
                log.warning('candidate prestart ready pid=%s request_wait_s=%.3f',
                            self._process.pid, time.monotonic() - wait_started)
            except (TimeoutError, EOFError, OSError, RuntimeError) as error:
                log.warning('candidate prestart unavailable; using fresh candidate: %s', error)
                self._reap(received=False)
                return None
            self._connection.send((layouts, seeds), deadline)
            status, result = self._connection.recv(deadline)
            exitcode, forced = self._reap(received=True, status=status)
            if forced or exitcode != 0:
                raise RuntimeError(f'prestarted candidate cleanup failed (exit={exitcode}, forced={forced})')
            return status, result
        except BaseException:
            if self._pidfd is not None:
                self._reap(received=False)
            raise

    def _reap(self, *, received, status=None):
        self._parent.close()
        pidfd, self._pidfd = self._pidfd, None
        pid = self._process.pid
        result = finish_candidate(self._process, pidfd, received=received,
                                  close_timeout=shared_timeouts(self._config)['candidate_close'], status=status)
        log.warning('candidate prestart reaped pid=%s status=%s exit=%s forced=%s',
                    pid, status, *result)
        return result

    def close(self):
        if self._pidfd is None:
            return
        try:
            # Closing an unused startup is bounded; do not wait indefinitely on Kit.
            self._reap(received=False)
        finally:
            self._parent.close()
