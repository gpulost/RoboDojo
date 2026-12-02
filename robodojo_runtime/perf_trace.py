"""Optional, passive wall-clock phase tracing for shared-world diagnostics.

Set ROBODOJO_PERF_TRACE_DIR to an existing writable directory. No observations,
model outputs, actions, seeds or configuration values are stored. Each outer
operation emits one JSONL record; nested timing is aggregated in memory.
"""
import functools
import json
import os
import threading
import time
from contextlib import contextmanager

_local = threading.local()


@contextmanager
def phase(name):
    directory = os.environ.get("ROBODOJO_PERF_TRACE_DIR")
    if not directory:
        yield
        return
    stack = getattr(_local, "stack", None)
    outer = stack is None
    if outer:
        stack = _local.stack = {"phases": {}, "failed": False}
    start = time.monotonic_ns()
    try:
        yield
    except BaseException:
        stack["failed"] = True
        raise
    finally:
        elapsed = time.monotonic_ns() - start
        entry = stack["phases"].setdefault(name, {"count": 0, "inclusive_ns": 0})
        entry["count"] += 1
        entry["inclusive_ns"] += elapsed
        if outer:
            try:
                record = {"pid": os.getpid(), "outer": name,
                          "monotonic_end_ns": time.monotonic_ns(), **stack}
                path = os.path.join(directory, f"phase-{os.getpid()}.jsonl")
                with open(path, "a", encoding="utf-8") as output:
                    output.write(json.dumps(record, separators=(",", ":")) + "\n")
            except (OSError, TypeError, ValueError):
                # Telemetry must not replace a successful result or an exception.
                pass
            finally:
                del _local.stack


def traced(name):
    def decorate(fn):
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            with phase(name):
                return fn(*args, **kwargs)
        return wrapper
    return decorate


def record_process_memory(label):
    """Optionally record Linux process memory at rare lifecycle boundaries."""
    directory = os.environ.get("ROBODOJO_PERF_MEMORY_DIR")
    if not directory:
        return
    try:
        fields = {}
        wanted = {"Rss", "Pss", "Anonymous", "Private_Clean", "Private_Dirty",
                  "Shared_Clean", "Shared_Dirty", "Swap", "AnonHugePages"}
        with open("/proc/self/smaps_rollup", encoding="ascii") as source:
            for line in source:
                name, separator, rest = line.partition(":")
                if separator and name in wanted:
                    fields[name + "_kib"] = int(rest.strip().split()[0])
        record = {"pid": os.getpid(), "label": label,
                  "monotonic_ns": time.monotonic_ns(), "fields": fields}
        with open(os.path.join(directory, f"memory-{os.getpid()}.jsonl"), "a", encoding="utf-8") as output:
            output.write(json.dumps(record, separators=(",", ":")) + "\n")
    except (OSError, ValueError, IndexError, TypeError):
        # Passive diagnostic; preserve simulator result and exception.
        pass
