"""One synchronized Replicator capture per observation on a resident tiled World."""

from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
import signal
import time

from .perf_trace import phase


_ORCHESTRATOR_ENABLED = "/exts/omni.replicator.core/Orchestrator/enabled"
_RT_SUBFRAMES = "/omni/replicator/RTSubframes"
_AA_OP = "/rtx/post/aa/op"
_KIT_AA_MODES = {2: "FXAA", 4: "DLAA"}
DEFAULT_WARM_RESET_RT_SUBFRAMES = 4
KIT_ARGS = (
    " --/app/hydraEngine/waitIdle=1 --/app/updateOrder/checkForHydraRenderComplete=1000"
    f" --{_ORCHESTRATOR_ENABLED}=true --{_RT_SUBFRAMES}=1"
)


def warm_reset_rt_subframes(config):
    value = config.get("shared_world_zero_delay_warm_reset_rt_subframes")
    if value is None:
        return DEFAULT_WARM_RESET_RT_SUBFRAMES
    if type(value) is not int or value < 1:
        raise ValueError("shared_world_zero_delay_warm_reset_rt_subframes must be a positive integer")
    return value


def enabled(config):
    mode = config.get("shared_world_capture_mode", "render")
    if mode not in ("render", "zero_delay"):
        raise ValueError(f"Unknown shared_world_capture_mode {mode!r}")
    aa_mode = config.get("shared_world_zero_delay_aa_mode")
    if aa_mode is not None:
        if aa_mode not in _KIT_AA_MODES.values():
            raise ValueError("shared_world_zero_delay_aa_mode must be FXAA or DLAA")
        if mode != "zero_delay":
            raise ValueError("shared_world_zero_delay_aa_mode requires shared_world_capture_mode=zero_delay")
    warm_subframes = config.get("shared_world_zero_delay_warm_reset_rt_subframes")
    if warm_subframes is not None:
        warm_reset_rt_subframes(config)
        if mode != "zero_delay":
            raise ValueError("shared_world_zero_delay_warm_reset_rt_subframes requires shared_world_capture_mode=zero_delay")
    warm_flush = config.get("shared_world_zero_delay_warm_reset_flush_dlaa")
    if warm_flush is not None:
        if type(warm_flush) is not bool:
            raise ValueError("shared_world_zero_delay_warm_reset_flush_dlaa must be a bool")
        if mode != "zero_delay":
            raise ValueError("shared_world_zero_delay_warm_reset_flush_dlaa requires shared_world_capture_mode=zero_delay")
    if mode != "zero_delay":
        return False
    if not config.get("shared_world") or config.get("shared_world_camera_mode", "tiled") != "tiled":
        raise ValueError("zero_delay requires a shared World with tiled cameras")
    if config.get("shared_world_capture_extra_reads", 0) or config.get("shared_world_warm_reset_extra_captures", 0):
        raise ValueError("zero_delay requires zero extra camera reads")
    return True


def verify_aa_mode(requested):
    """Read the RTX realtime AA mode after IsaacLab has initialized its SimulationContext."""
    import carb.settings

    settings = carb.settings.get_settings()
    renderer = settings.get("/rtx/rendermode")
    op = settings.get("/rtx/post/aa/op")
    actual = _KIT_AA_MODES.get(op)
    if str(renderer).lower() != "raytracedlighting" or actual != requested:
        raise RuntimeError(f"Expected zero_delay {requested} anti-aliasing, "
                           f"got Kit renderer={renderer!r}, /rtx/post/aa/op={op!r}")
    return {"effective_aa_mode": actual, "kit_aa_op": op}


def verify_kit_settings():
    import carb.settings

    settings = carb.settings.get_settings()
    idle = settings.get("/app/hydraEngine/waitIdle")
    order = settings.get("/app/updateOrder/checkForHydraRenderComplete")
    # The IsaacLab headless rendering experience disables this graph by default.
    # Replicator 1.12.27 step() waits indefinitely for its first scheduled frame
    # if the graph and its update subscription cannot be created.
    orchestrator = settings.get(_ORCHESTRATOR_ENABLED)
    if idle != 1 or order != 1000 or orchestrator != 1:
        raise RuntimeError(f"zero_delay Kit settings did not take effect: waitIdle={idle}, "
                           f"render order={order}, orchestrator enabled={orchestrator}")
    return {"hydra_wait_idle": bool(idle), "hydra_render_complete_order": int(order),
            "replicator_orchestrator_enabled": bool(orchestrator)}


@contextmanager
def _render_deadline(deadline):
    """Bound the synchronous SDK update loop in the Linux World worker's main thread."""
    if not math.isfinite(deadline):
        yield
        return
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError("zero_delay synchronized render deadline expired")
    # Each World owns its process. Never replace a signal timer from another component.
    if signal.getitimer(signal.ITIMER_REAL)[0]:
        raise RuntimeError("zero_delay World already has an active ITIMER_REAL")

    def expired(_signum, _frame):
        raise TimeoutError("zero_delay Replicator render exceeded its deadline")

    previous = signal.signal(signal.SIGALRM, expired)
    try:
        signal.setitimer(signal.ITIMER_REAL, remaining)
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


def capture_once(env, lanes, *, cold, deadline, directory, observe_products,
                 rt_subframes=1, flush_dlaa=False):
    import carb.settings
    import omni.replicator.core as rep
    from isaacsim.core.simulation_manager import SimulationManager
    from isaaclab.sim.utils import is_stage_loading

    if type(rt_subframes) is not int or rt_subframes < 1:
        raise ValueError("zero_delay rt_subframes must be a positive integer")
    manager = env.capture_manager
    paths = [str(v._render_product_path) for v in manager.tiled_cameras]
    if manager.per_camera_render_products or len(paths) != 3 or len(set(paths)) != 3:
        raise RuntimeError(f"zero_delay expects three separate tiled camera products, got {paths}")
    if cold:
        verify_kit_settings()
        manager.rgb_read_counts = dict.fromkeys(paths, 0)
    counts_before = dict(manager.rgb_read_counts)
    sim = env.sim.sim
    tick = int(sim.current_time_step_index)
    sim_time = float(sim.current_time)
    started = time.monotonic()

    # Keep physics frozen during Kit updates, as IsaacLab's SimulationContext.render() does.
    # Replicator steps only the render here; each incoming lane action already advanced PhysX.
    key = "/app/player/playSimulations"
    settings = carb.settings.get_settings()
    previous = settings.get(key)
    previous_rt_subframes = settings.get(_RT_SUBFRAMES)
    previous_aa_op = settings.get(_AA_OP)
    did_flush_dlaa = False
    settings.set_bool(key, False)
    try:
        if cold:
            # Match IsaacLab's asset/texture readiness query, without issuing RGB captures.
            with phase("camera.cold_asset_wait"):
                while True:
                    pending = is_stage_loading() or SimulationManager.assets_loading()
                    if time.monotonic() >= deadline:
                        raise TimeoutError("zero_delay cold stage assets or textures did not become ready")
                    if not pending:
                        break
                    env.render()
                    # SimulationContext.render() restores playSimulations=True after its Kit update.
                    settings.set_bool(key, False)
        render_started = time.monotonic()
        sim.forward()
        # On warm reset of fluid scenes, DLAA's temporal feedback can lock onto a
        # disappeared bright isosurface (zero motion vectors on the table underneath).
        # One silent AA-off render clears DLAA history before re-enabling DLAA and
        # converging with rt_subframes >= 4, preserving single RGB readback semantics.
        if flush_dlaa and not cold and previous_aa_op == 4:
            with phase("camera.flush_dlaa"), _render_deadline(deadline):
                settings.set_int(_RT_SUBFRAMES, 1)
                settings.set_int(_AA_OP, 0)
                try:
                    rep.orchestrator.step(delta_time=0.0, pause_timeline=False, rt_subframes=1, wait_for_render=True)
                finally:
                    settings.set_int(_AA_OP, int(previous_aa_op))
            did_flush_dlaa = True
        # RoboDojo raises this floor to three while creating a DomeLight. Replicator
        # uses max(global floor, step argument) even when step requests fewer.
        settings.set_int(_RT_SUBFRAMES, rt_subframes)
        actual_subframes = settings.get(_RT_SUBFRAMES)
        if actual_subframes != rt_subframes:
            raise RuntimeError(f"zero_delay could not set {rt_subframes} RT subframe(s), got {actual_subframes}")
        with phase("camera.sync_render"), observe_products(paths, immediate=True) as frames, _render_deadline(deadline):
            rep.orchestrator.step(delta_time=0.0, pause_timeline=False, rt_subframes=rt_subframes, wait_for_render=True)
        if not frames.ready():
            raise RuntimeError(f"zero_delay missing fresh product frame: target={frames.target}, "
                               f"seen={frames.seen}, expected={paths}")
        rendered = time.monotonic()
        with phase("camera.get_obs"):
            raw = env.obs_manager.get_obs(env_idx_list=lanes)
    finally:
        if did_flush_dlaa or (previous_aa_op is not None and settings.get(_AA_OP) != previous_aa_op):
            settings.set_int(_AA_OP, int(previous_aa_op))
        settings.set_int(_RT_SUBFRAMES, previous_rt_subframes)
        settings.set_bool(key, previous)

    finished = time.monotonic()
    counts = {path: manager.rgb_read_counts[path] - counts_before[path] for path in paths}
    if any(count != 1 for count in counts.values()):
        raise RuntimeError(f"zero_delay expected one RGB readback per product, got {counts}")
    if tick != sim.current_time_step_index or sim_time != sim.current_time:
        raise RuntimeError("zero_delay camera capture advanced the physics clock")
    if finished >= deadline:
        raise TimeoutError("zero_delay synchronized capture exceeded its deadline")

    record = {"physics_tick": tick, "sim_time": sim_time, "target_frame": frames.target,
              "product_frames": frames.seen, "rgb_reads": counts, "lanes": list(lanes),
              "cold": cold, "rt_subframes": actual_subframes, "flush_dlaa": did_flush_dlaa,
              "asset_wait_s": render_started - started,
              "sync_render_s": rendered - render_started, "readback_s": finished - rendered}
    path = Path(directory) / f"zero-delay-{os.getpid()}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as log:
        log.write(json.dumps(record, separators=(",", ":")) + "\n")
    return raw
