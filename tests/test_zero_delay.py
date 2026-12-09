from contextlib import contextmanager
import json
import signal
import sys
import time
from types import ModuleType, SimpleNamespace

import pytest

from robodojo_runtime import zero_delay
from robodojo_runtime.shared_world import _CameraFrameBarrier


def install_module(monkeypatch, path, **attrs):
    parent_name, _, name = path.rpartition(".")
    if parent_name and parent_name not in sys.modules:
        install_module(monkeypatch, parent_name)
    module = ModuleType(path)
    module.__dict__.update(attrs)
    monkeypatch.setitem(sys.modules, path, module)
    if parent_name:
        monkeypatch.setattr(sys.modules[parent_name], name, module, raising=False)


@pytest.fixture
def world(monkeypatch):
    clock = SimpleNamespace(current_time_step_index=35, current_time=3.5, forward=lambda: None)
    settings = {"/app/hydraEngine/waitIdle": True, "/app/updateOrder/checkForHydraRenderComplete": 1000,
                "/exts/omni.replicator.core/Orchestrator/enabled": True,
                "/omni/replicator/RTSubframes": 3, "/app/player/playSimulations": True}
    kit = SimpleNamespace(get=settings.get, set_bool=settings.__setitem__, set_int=settings.__setitem__)
    install_module(monkeypatch, "carb.settings", get_settings=lambda: kit)
    events = []
    paths = ["/head", "/left", "/right"]
    manager = SimpleNamespace(per_camera_render_products=False,
                              tiled_cameras=[SimpleNamespace(_render_product_path=p) for p in paths])
    frame = _CameraFrameBarrier(paths)
    @contextmanager
    def observe(expected, *, immediate):
        assert immediate and expected == paths
        frame.pre_update(9)
        yield frame

    def step(**args):
        assert args == dict(rt_subframes=1, delta_time=0.0, wait_for_render=True, pause_timeline=False)
        assert not settings["/app/player/playSimulations"]
        assert settings["/omni/replicator/RTSubframes"] == 1
        events.append("step")
        for path in paths:
            frame.rendered(path, 9)

    rep = SimpleNamespace(step=step)
    install_module(monkeypatch, "omni.replicator.core", orchestrator=rep)
    pending = [True]
    install_module(monkeypatch, "isaacsim.core.simulation_manager",
                   SimulationManager=SimpleNamespace(assets_loading=lambda: bool(pending)))
    install_module(monkeypatch, "isaaclab.sim.utils", is_stage_loading=lambda: False)

    def render():
        events.append("warmup")
        pending.clear()
        settings["/app/player/playSimulations"] = True

    def get_obs(env_idx_list):
        assert env_idx_list == [1, 3]
        events.append("read")
        for path in paths:
            manager.rgb_read_counts[path] += 1
        return {"ok": True}

    env = SimpleNamespace(render=render, sim=SimpleNamespace(sim=clock), capture_manager=manager,
                          obs_manager=SimpleNamespace(get_obs=get_obs))
    return SimpleNamespace(env=env, settings=settings, rep=rep, events=events, observe=observe, frame=frame)


def capture(world, directory, cold):
    return zero_delay.capture_once(world.env, [1, 3], cold=cold, deadline=float("inf"),
                                   directory=directory, observe_products=world.observe)


def test_first_and_warm_each_read_all_views_once_without_moving_physics(world, tmp_path):
    assert capture(world, tmp_path, True) == {"ok": True}
    assert capture(world, tmp_path, False) == {"ok": True}
    assert world.events == ["warmup", "step", "read", "step", "read"]
    assert world.settings["/app/player/playSimulations"] is True
    records = [json.loads(s) for s in next(tmp_path.glob("zero-delay-*.jsonl")).read_text().splitlines()]
    assert [row["cold"] for row in records] == [True, False]
    for row in records:
        assert row["physics_tick"] == 35 and row["target_frame"] == 9
        assert row["rt_subframes"] == 1
        assert row["rgb_reads"] == {p: 1 for p in ("/head", "/left", "/right")}
    assert world.settings["/omni/replicator/RTSubframes"] == 3


def test_rejects_delayed_product_before_readback(world, tmp_path):
    original = world.rep.step
    def stale(**args):
        original(**args)
        world.frame.rendered("/right", 8)
    world.rep.step = stale
    with pytest.raises(RuntimeError, match="missing fresh product"):
        capture(world, tmp_path, True)
    assert "read" not in world.events
    assert world.settings["/app/player/playSimulations"] is True


def test_rejects_timeline_advance(world, tmp_path):
    original = world.rep.step
    def advanced(**args):
        original(**args)
        world.env.sim.sim.current_time_step_index += 1
    world.rep.step = advanced
    with pytest.raises(RuntimeError, match="advanced the physics"):
        capture(world, tmp_path, True)


def test_requires_effective_kit_settings(world, tmp_path):
    world.settings["/app/hydraEngine/waitIdle"] = False
    with pytest.raises(RuntimeError, match="did not take effect"):
        capture(world, tmp_path, True)
    assert not world.events


def test_overrides_headless_experience_and_rejects_disabled_orchestrator(world, tmp_path):
    key = "/exts/omni.replicator.core/Orchestrator/enabled"
    assert f"--{key}=true" in zero_delay.KIT_ARGS.split()
    assert "--/omni/replicator/RTSubframes=1" in zero_delay.KIT_ARGS.split()
    world.settings[key] = False
    with pytest.raises(RuntimeError, match="orchestrator enabled=False"):
        capture(world, tmp_path, True)
    assert not world.events


def test_stalled_sdk_loop_honors_deadline_and_restores_settings(world, tmp_path):
    def stall(**args):
        while True:
            time.sleep(0.01)
    world.rep.step = stall
    previous_handler = signal.getsignal(signal.SIGALRM)
    with pytest.raises(TimeoutError, match="Replicator render exceeded"):
        zero_delay.capture_once(world.env, [1, 3], cold=True, deadline=time.monotonic() + 0.1,
                                directory=tmp_path, observe_products=world.observe)
    assert signal.getsignal(signal.SIGALRM) == previous_handler
    assert signal.getitimer(signal.ITIMER_REAL) == (0.0, 0.0)
    assert world.settings["/app/player/playSimulations"] is True
    assert world.settings["/omni/replicator/RTSubframes"] == 3
    assert "read" not in world.events


def test_late_asset_ready_cannot_begin_a_frame(world, tmp_path, monkeypatch):
    original = world.env.render
    monotonic = [10.]
    monkeypatch.setattr(zero_delay, "time", SimpleNamespace(monotonic=lambda: monotonic[0]))

    def late():
        original()
        monotonic[0] = 12.

    world.env.render = late
    world.env.sim.sim.forward = lambda: pytest.fail("Late assets began a render")
    with pytest.raises(TimeoutError, match="cold stage assets or textures"):
        zero_delay.capture_once(world.env, [1, 3], cold=True, deadline=11.,
                                directory=tmp_path, observe_products=world.observe)
    assert world.events == ["warmup"]
    assert world.settings["/app/player/playSimulations"] is True
    assert not list(tmp_path.glob("zero-delay-*.jsonl"))


def test_zero_delay_configuration_preserves_other_modes():
    assert not zero_delay.enabled({})
    assert zero_delay.enabled({"shared_world_capture_mode": "zero_delay", "shared_world": True})
    with pytest.raises(ValueError, match="extra"):
        zero_delay.enabled({"shared_world_capture_mode": "zero_delay", "shared_world": True,
                            "shared_world_capture_extra_reads": 7})


@pytest.mark.parametrize("name, op", [("FXAA", 2), ("DLAA", 4)])
def test_requested_aa_mode_matches_effective_kit_renderer(world, name, op):
    world.settings["/rtx/rendermode"] = "RaytracedLighting"
    world.settings["/rtx/post/aa/op"] = op
    assert zero_delay.verify_aa_mode(name) == {"effective_aa_mode": name, "kit_aa_op": op}
    world.settings["/rtx/rendermode"] = "PathTracing"
    with pytest.raises(RuntimeError, match="Kit renderer"):
        zero_delay.verify_aa_mode(name)
    world.settings["/rtx/rendermode"] = "RaytracedLighting"
    world.settings["/rtx/post/aa/op"] = 3
    with pytest.raises(RuntimeError, match="/rtx/post/aa/op=3"):
        zero_delay.verify_aa_mode(name)


@pytest.mark.parametrize("config", [
    {}, {"shared_world": True}, {"shared_world_capture_mode": "zero_delay"},
    {"shared_world": True, "shared_world_capture_mode": "zero_delay", "shared_world_camera_mode": "per_camera"},
])
def test_explicit_aa_requires_shared_tiled_zero_delay(config):
    with pytest.raises(ValueError, match="(zero_delay|shared World)"):
        zero_delay.enabled({**config, "shared_world_zero_delay_aa_mode": "FXAA"})


def test_invalid_aa_rejected_before_native_setup():
    from robodojo_runtime.bridge import NativeEnv
    with pytest.raises(ValueError, match="FXAA or DLAA"):
        NativeEnv({"shared_world": True, "shared_world_capture_mode": "zero_delay",
                   "shared_world_zero_delay_aa_mode": "TAA"})
