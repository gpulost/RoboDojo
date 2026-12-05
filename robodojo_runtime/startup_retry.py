"""Optional, once-only replacement of a failed initial shared World or group."""

import json
import logging
import os
import re
import stat
import shlex
import tempfile
import threading
from pathlib import Path
from uuid import uuid4

logger = logging.getLogger(__name__)


def validate_startup_retry(config):
    enabled = config.get("shared_world_startup_retry", False)
    if type(enabled) is not bool:
        raise ValueError("shared_world_startup_retry must be a boolean")
    if enabled:
        if not config.get("shared_world") or config.get("shared_world_reset_mode") != "reset_dr_fast":
            raise ValueError("shared_world_startup_retry requires a shared World with reset_dr_fast")
        seed = config.get("layout_rng_seed")
        if config.get("random") and (type(seed) is not int or seed < 0):
            raise ValueError("shared_world_startup_retry with random=true requires layout_rng_seed")
        kit_args = config.get("kit_args", "")
        if not isinstance(kit_args, str):
            raise ValueError("shared_world_startup_retry requires kit_args to be a string")
        options = shlex.split(kit_args)
        if any(arg.split("=", 1)[0].lstrip("-") == "/log/file" for arg in options):
            raise ValueError("shared_world_startup_retry cannot reuse an explicit Kit /log/file across attempts")
        from robodojo_runtime.world_log_gate import log_gate_config

        monitor = log_gate_config(config)
        if monitor is None or monitor["retention"] != "rolling":
            raise ValueError("shared_world_startup_retry requires an explicit rolling shared_world_log_monitor")
    return enabled


class InitialWorldLogs:
    """Fix both evidence destinations before launching each owned process."""

    def __init__(self):
        self.sources = []

    def prepare(self, config):
        return _bounded_io(self._prepare, config)

    def _prepare(self, config):
        root = Path(config["save_dir"]).resolve()
        if any(c.isspace() for c in str(root)):
            raise ValueError("shared_world_startup_retry requires a save_dir without whitespace for Kit /log/file")
        root.mkdir(parents=True, exist_ok=True)
        native = Path(tempfile.mkdtemp(prefix="kit-", dir=root)) / f"kit_{uuid4().hex}.log"
        monitor = config["shared_world_log_monitor"]
        inherited = Path(tempfile.mkdtemp(prefix="startup-", dir=monitor["directory"]))
        self.sources.append((native, inherited, str(config["save_dir"])))
        logger.info("Initial RoboDojo World logs: native=%s inherited=%s", native, inherited)
        return {**config, "kit_args": f"{config.get('kit_args', '')} --/log/file={native}",
                "shared_world_log_monitor": {**monitor, "directory": str(inherited)}}

    def confirm(self, error):
        # A PFS read may block in the kernel. The audit only reads the reaped
        # attempt's files; a late result cannot authorize another process.
        try:
            return _bounded_io(self._confirmed, error)
        except Exception:
            logger.exception("Could not verify original RoboDojo startup logs")
            return False

    def _confirmed(self, error):
        expected = int(error.robodojo_failure["category"] == "kit_log_gate")
        events = 0
        for native, inherited, save_dir in self.sources:
            receipt_path, = inherited.glob("world-*/monitor.json")
            receipt = json.loads(_closed_bytes(receipt_path, 1 << 20))
            if (receipt["world_save_dir"] != save_dir or receipt["full_raw_history_available"] is not True
                    or receipt["stream_integrity_complete"] is not True
                    or receipt["line_classification_complete"] is not True
                    or receipt["supervisor_cleanup_failure"] is not None
                    or sorted(receipt["closed_streams"]) != ["stderr", "stdout"]
                    or receipt["reader_alive"] or receipt["writer_alive"]
                    or any(receipt["discarded"].values())
                    or not (receipt["observed"] == receipt["stored"] == receipt["counts"])):
                return False
            count = receipt["severity_counts"]["Error"]
            if (type(receipt["live_pid"]) is not int or receipt["live_pid"] <= 0
                    or type(receipt["live_start_ticks"]) is not int or receipt["live_start_ticks"] <= 0
                    or type(count) is not int or count not in (0, 1) or receipt["severity_counts"]["Fatal"] != 0):
                return False
            banner = b"[Info] [carb] Logging to file: " + os.fsencode(native)
            announced = set()
            for name in ("stdout", "stderr"):
                segments = receipt["retained_ranges"][name]
                pieces = []
                for suffix in ("previous", "current"):
                    size = segments[suffix + "_bytes"]
                    if size or suffix == "current":
                        raw = _closed_bytes(receipt_path.parent / f"{name}.tail.{suffix}", 64 << 20)
                        if len(raw) != size:
                            return False
                        pieces.append(raw)
                raw = b"".join(pieces)
                if (segments["start_offset"] != 0 or segments["end_offset"] != len(raw)
                        or receipt["observed"][name] != len(raw)
                        or b"Traceback (most recent call last):" in raw):
                    return False
                announced.update(re.findall(rb"\[Info\] \[carb\] Logging to file: ([^\r\n]+)", raw))
            if announced != {os.fsencode(native)}:
                return False
            # Keep an inherited-stream Error and its identical native record as
            # one diagnosis. An extra, mismatching or file-only Error blocks replay.
            detail = receipt["failure"]
            if count:
                if not isinstance(detail, str) or str(error) != f"RoboDojo log gate: {detail}":
                    return False
            elif detail is not None:
                return False
            data = _closed_bytes(native, 64 << 20).replace(b"\r\n", b"\n")
            if b"\r" in data:
                return False
            path = os.fsencode(native)
            if not data.startswith(banner + b"\n") or not data.endswith(b"\n") or b"\0" in data:
                return False
            commands = re.findall(rb"(?m)^.*?\[omni\.kit\.app\.plugin\] Cmd: ([^\r\n]+)$", data)
            arg = b"--/log/file=" + path
            if len(commands) != 1 or [v for v in commands[0].split() if v.startswith(b"--/log/file=")] != [arg]:
                return False
            if re.search(rb"\[Fatal\]|Traceback \(most recent call last\):", data, re.I):
                return False
            records = [line for line in data.splitlines() if b"[error]" in line.lower()]
            if records:
                if count != 1 or len(records) != 1 or records[0].lower().count(b"[error]") != 1:
                    return False
                record = records[0].decode("utf-8").strip()
                if detail not in (f"Kit Error on stdout: {record}", f"Kit Error on stderr: {record}"):
                    return False
            events += count
        return bool(self.sources) and events == expected


def _bounded_io(function, *args):
    result = []
    errors = []
    def run():
        try:
            result.append(function(*args))
        except BaseException as error:
            errors.append(error)
    thread = threading.Thread(target=run, daemon=True, name="robodojo-startup-evidence")
    thread.start()
    thread.join(timeout=5)
    if thread.is_alive():
        raise TimeoutError("RoboDojo startup evidence I/O exceeded its five-second deadline")
    if errors:
        raise errors[0]
    return result[0]


def _closed_bytes(path, limit):
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as stream:
        before = os.fstat(stream.fileno())
        if not stat.S_ISREG(before.st_mode) or before.st_nlink != 1 or before.st_size > limit:
            raise ValueError("Missing or oversized RoboDojo startup log")
        data = stream.read(before.st_size + 1)
        after = os.stat(path, follow_symlinks=False)
        if (len(data) != before.st_size or before.st_size != after.st_size
                or before.st_mtime_ns != after.st_mtime_ns or not os.path.samestat(before, after)):
            raise ValueError("RoboDojo startup log changed during its closed-file audit")
        return data


def retryable(error, phase):
    info = getattr(error, "robodojo_failure", {})
    if (not isinstance(info, dict) or info.get("phase") != phase or info.get("state_invalid") is not True
            or info.get("cleanup_status") != "completed" or info.get("secondary_kit_events")
            or info.get("unobserved_peer_worlds") or info.get("secondary_failures")
            or getattr(error, "_robodojo_ambiguous_group_failure", False)):
        return False
    from robodojo_runtime.worker_lifecycle import KitLogGateError

    counts = info.get("recognized_kit_severity_counts")
    if (not isinstance(counts, dict) or counts.get("complete") is not True or counts.get("incomplete_reasons")
            or type(counts.get("error")) is not int or type(counts.get("fatal")) is not int or counts["fatal"]):
        return False
    if isinstance(error, TimeoutError):
        return (info.get("category") in ("timeout", "cold_capture_timeout")
                and info.get("kit_severity") == "unknown" and counts["error"] == 0)
    return (isinstance(error, KitLogGateError) and info.get("category") == "kit_log_gate"
            and info.get("kit_severity") == "error" and counts["error"] == 1)


class InitialWorldRetry:
    """Own both attempts on the same side of the Ray boundary as the simulator."""

    def __init__(self, create, lanes, confirm_logs):
        self._create = create
        self._confirm_logs = confirm_logs
        self._lanes = lanes
        self._available = True
        self._reset = None
        self._first_failure = None
        self._calls = threading.Lock()
        self._state = threading.Condition()
        self._creating = False
        self._closing = threading.Event()
        self._owner = None
        try:
            self._owner = create(1)
        except Exception as error:
            if not retryable(error, "startup"):
                raise
            self._replace(error)

    def _replace(self, first):
        self._available = False
        self._first_failure = (dict(first.robodojo_failure), f"{type(first).__name__}: {str(first)[:512]}")
        logger.warning("Initial RoboDojo World failed before observation; checking cleanup for one replacement. "
                       "reset=%s failure=%s", self._reset, first.robodojo_failure, exc_info=True)
        # A typed supervisor receipt covers a constructor that never returned.
        # When a handle exists, also require its public close to confirm cleanup.
        try:
            if self._owner is not None:
                self._owner.close(False)
            if not self._closing.is_set() and not self._confirm_logs(first):
                logger.error("Original startup logs could not confirm a clean timeout or a single matching Kit Error")
                raise first
            with self._state:
                if self._closing.is_set():
                    raise first
                self._creating = True
            replacement = None
            try:
                replacement = self._create(2)
            finally:
                with self._state:
                    if replacement is not None:
                        self._owner = replacement
                    self._creating = False
                    self._state.notify_all()
            if self._closing.is_set():
                raise first
        except BaseException as error:
            self._closing.set()
            if error is not first:
                self._note_first(error)
            raise

    def _note_first(self, error):
        if self._first_failure is not None:
            info, detail = self._first_failure
            error.robodojo_initial_failure = dict(info)
            if hasattr(error, "add_note"):
                error.add_note(f"Original RoboDojo startup attempt: {detail}")

    def _retire_failed_replacement(self, error):
        self._note_first(error)
        try:
            self.close(False)
        except Exception as cleanup:
            if hasattr(error, "add_note"):
                error.add_note(f"Replacement World cleanup failed: {cleanup}")
            raise error from cleanup

    def _dispatch(self, method, *args):
        # The same condition orders RPC admission and close. A previously
        # admitted RPC can be interrupted by closing the native owner.
        with self._state:
            if self._closing.is_set():
                raise RuntimeError("RoboDojo shared world is closed")
            owner = self._owner
        return owner.call(method, *args)

    def call(self, method, *args):
        if not self._calls.acquire(blocking=False):
            raise RuntimeError("A RoboDojo shared world call is already in progress")
        try:
            if self._closing.is_set():
                raise RuntimeError("RoboDojo shared world is closed")
            if self._available:
                if method == "reset" and self._reset is None and len(args[0]) == self._lanes:
                    # VectorEnv has already validated the global lane indices and seeds.
                    self._reset = tuple(list(values) for values in args)
                elif method != "get_obs" or self._reset is None:
                    # Includes step before its RPC, a second/partial reset, and exposing topology.
                    self._available = False
            try:
                result = self._dispatch(method, *args)
            except BaseException as first:
                phase = "first_observation" if method == "get_obs" else method
                if not self._available or self._closing.is_set() or not retryable(first, phase):
                    self._available = False
                    if self._first_failure is not None:
                        self._retire_failed_replacement(first)
                    raise
                self._replace(first)
                try:
                    if method == "get_obs":
                        self._dispatch("reset", *self._reset)
                    result = self._dispatch(method, *args)
                except BaseException as error:
                    self._retire_failed_replacement(error)
                    raise
            if self._closing.is_set():
                raise RuntimeError("RoboDojo shared world was closed during the call")
            if method in ("get_obs", "step"):
                self._available = False
                self._reset = None
                if self._first_failure is not None:
                    logger.info("Replacement RoboDojo World returned its first observation")
                    self._first_failure = None
            return result
        finally:
            self._calls.release()

    def close(self, clear_cache):
        with self._state:
            self._closing.set()
            self._state.wait_for(lambda: not self._creating)
            owner = self._owner
        if owner is not None:
            owner.close(clear_cache)
