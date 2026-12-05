"""Check native Kit readiness before constructing a shared World's task scene."""

import math
import time


class KitReadinessError(RuntimeError):
    """Kit could not confirm readiness within the configured startup budget."""


def readiness_timeout(config):
    seconds = config.get("shared_world_kit_ready_timeout_s")
    if seconds is None:
        return None
    if not config.get("shared_world") or isinstance(seconds, bool) or not isinstance(seconds, (int, float)):
        raise ValueError("shared_world_kit_ready_timeout_s requires a shared World and positive finite seconds")
    if not (math.isfinite(seconds) and seconds > 0):
        raise ValueError("shared_world_kit_ready_timeout_s must be positive finite seconds")
    return float(seconds)


def wait_for_kit_ready(simulation_app, seconds):
    """Pump Kit's main loop only while the public IApp readiness flag is false."""
    deadline = time.monotonic() + seconds
    updates = 0
    try:
        app = simulation_app.app
        while True:
            ready = app.is_app_ready()
            if type(ready) is not bool:
                raise TypeError(f"IApp.is_app_ready() returned {type(ready).__name__}")
            if time.monotonic() >= deadline:
                break
            if ready:
                return
            app.update()
            updates += 1
    except Exception as error:
        raise KitReadinessError(f"Kit readiness check failed after {updates} updates") from error
    raise KitReadinessError(f"Kit readiness deadline of {seconds:g}s expired after {updates} updates")
