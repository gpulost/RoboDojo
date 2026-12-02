"""Scoped optional timing of simulator startup without patching installed SDKs."""
from contextlib import contextmanager
from functools import wraps
import os

from .perf_trace import phase, record_process_memory

_MISSING = object()


@contextmanager
def _temporary_timing(specs):
    installed = []
    try:
        for cls, name, label in specs:
            own = cls.__dict__.get(name, _MISSING)
            original = getattr(cls, name)
            def make_wrapper(original_fn, phase_name):
                @wraps(original_fn)
                def wrapper(*args, **kwargs):
                    with phase(phase_name):
                        result = original_fn(*args, **kwargs)
                    record_process_memory(phase_name + '.after')
                    return result
                return wrapper
            setattr(cls, name, make_wrapper(original, label))
            installed.append((cls, name, own))
        yield
    finally:
        for cls, name, own in reversed(installed):
            if own is _MISSING:
                delattr(cls, name)
            else:
                setattr(cls, name, own)


@contextmanager
def trace_simulator_startup():
    if not os.environ.get('ROBODOJO_PERF_TRACE_DIR'):
        yield
        return
    # Imported only after the SimulationApp has been started.
    from isaaclab.envs.direct_rl_env import SimulationContext, InteractiveScene
    from isaacsim.core.api.simulation_context import SimulationContext as CoreSimulationContext
    with _temporary_timing([
        (SimulationContext, 'reset', 'simstart.lab_reset'),
        (CoreSimulationContext, 'reset', 'simstart.core_reset'),
        (SimulationContext, 'render', 'simstart.lab_render'),
        (InteractiveScene, 'update', 'simstart.scene_update'),
    ]):
        yield
