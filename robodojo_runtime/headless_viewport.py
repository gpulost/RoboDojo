"""Skip IsaacLab's display-only viewport controller for headless simulations.

RTX sensor render products do not use this controller. IsaacLab nonetheless
constructs it when RTX sensors enable PARTIAL_RENDERING, and its default camera
can be absent from the active viewport's stage in a headless Kit process.
"""

from contextlib import contextmanager
from threading import RLock


_VIEWPORT_CONSTRUCTION_LOCK = RLock()


@contextmanager
def headless_viewport_controller(direct_rl_env_module):
    """Override only the controller factory while one environment starts."""
    with _VIEWPORT_CONSTRUCTION_LOCK:
        original = direct_rl_env_module.ViewportCameraController

        def controller(env, cfg):
            if not env.sim.has_gui():
                return None
            return original(env, cfg)

        direct_rl_env_module.ViewportCameraController = controller
        try:
            yield
        finally:
            direct_rl_env_module.ViewportCameraController = original
