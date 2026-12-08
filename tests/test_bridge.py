# Copyright 2026 The RPent Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""CPU bridge contracts; the simulator boundary is replaced by small fakes."""

import os
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from robodojo_runtime import assets_root, bridge, source_root


def native_scene():
    events = []
    robots = [
        SimpleNamespace(
            type="target",
            arm_name=f"{arm}_arm",
            gripper_name=f"{arm}_ee",
            ee_type="gripper",
            gripper_move={"sign": sign, "mimic": [0, -1, 0]},
            gripper_scale=[0.0, 0.04],
        )
        for arm, sign in (("left", 1), ("right", -1))
    ]
    camera = {
        "color": np.zeros((2, 3, 3), dtype=np.uint8),
        "intrinsic_matrix": np.eye(3),
        "extrinsic_matrix": np.eye(4),
    }
    raw = {
        "vision": {key: dict(camera) for key in ("cam_head", "cam_left_wrist", "cam_right_wrist")},
        "state": {key: np.zeros(width) for key, width in zip(bridge.JOINT_KEYS, (6, 6, 1, 1))},
    }

    class Task:
        def reset(self, seed):
            events.append(("task_reset", seed))

    class Collect(Task):
        def reset(self, seed):
            events.append(("official", seed))
            self.take_action_cnt = [0]
            self.end_flag = [False]

    env = Collect()
    env.num_envs = 1
    env.step_lim = 3
    env.take_action_cnt = [0]
    env.end_flag = [False]
    env.seed_manager = SimpleNamespace(
        seed_info={0: {}}, get_seed_scene_info=lambda seed: {"template": seed}, get_layout_file_id=lambda index: 19
    )
    env.traj_recorder = SimpleNamespace(reset_all=lambda: events.append("recorder"))
    env.scene_manager = SimpleNamespace(
        layout_manager=SimpleNamespace(
            set_saved_layout=lambda i, value: events.append(("layout", i, value))
        )
    )
    env.robot_manager = SimpleNamespace(
        robot_list=robots,
        process_name=lambda name: name + "_joint_state",
        set_origin_endpose=lambda: events.append("origin"),
        set_robot_init_state=lambda: events.append("robot"),
    )
    env.obs_manager = SimpleNamespace(
        desc_manager=SimpleNamespace(get_one_description=lambda: ["Pick the object."]),
        reset=lambda: events.append("obs_reset"),
    )
    env.reward_manager = SimpleNamespace(
        get_reward=lambda **kw: [0.25],
        init_state=lambda: events.append("reward_init"),
    )
    env.get_score = lambda: events.append("score")
    env.run_reward = lambda: events.append("reward")
    env.setup_scene = lambda: events.append("setup")
    env.get_obs = lambda env_idx: raw
    env.apply_target = lambda control, index: events.append(("action", index, control))
    env.is_success = lambda env_idx: env.take_action_cnt[0] >= 2
    return env, events


@pytest.fixture
def native():
    obj = object.__new__(bridge.NativeEnv)
    obj.env, obj.events = native_scene()
    obj.app = None
    obj.task_config = {}
    obj.action_dims = (6, 6, 1, 1)
    obj.random = False
    obj._closed = False
    obj._terminated = obj._truncated = False
    obj._last_obs = None
    return obj


def test_import_without_isaac_and_asset_root(monkeypatch, tmp_path):
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; sys.modules['isaacsim']=None; sys.modules['isaaclab']=None; import robodojo_runtime.bridge",
        ],
        check=True,
    )
    monkeypatch.setenv("ROBODOJO_SOURCE_ROOT", str(tmp_path / "code"))
    monkeypatch.delenv("ROBODOJO_ASSETS_ROOT", raising=False)
    assert assets_root() == source_root()
    monkeypatch.setenv("ROBODOJO_ASSETS_ROOT", str(tmp_path / "data"))
    assert assets_root() == tmp_path / "data"


def test_reset_layout_and_random_template(native, monkeypatch):
    native.reset(0)
    assert native.events == [("official", 0), "score"]
    native.events.clear()
    native.random = True
    seeds = iter([0, 7654321])
    monkeypatch.setattr(bridge.random, "randrange", lambda *a: next(seeds))
    native.reset(99)
    assert native.env.env_seeds == [7654321]
    assert native.env.current_env_seed_map == {0: 7654321}
    assert native.env.take_action_cnt == [0]
    assert native.events == [
        "recorder",
        ("layout", 0, {"template": 0}),
        ("task_reset", [7654321]),
        "obs_reset",
        "setup",
        "origin",
        "robot",
        "reward_init",
        "reward",
        "score",
    ]


def _enable_native_benchmark(native, config):
    native.task_config = config
    native.random = True
    native._native_benchmark_rng = bridge._native_benchmark_stream(config, 1)
    native._native_benchmark_usable = True
    native._native_benchmark_episode = None
    native._native_benchmark_episode_count = 0
    native.env.seed_manager = SimpleNamespace(
        seed_info=list(range(23)), eval_seed=4,
        get_seed_scene_info=lambda index: {"template": index},
        get_layout_file_id=lambda index: 3 * index + 7,
    )
    native.env.sim = SimpleNamespace(sim=SimpleNamespace(current_time_step_index=500))
    native.env.physics_interface = SimpleNamespace(get_overwrite_gpu_setting=lambda: 1)


def test_holder_timing_disables_observer_without_changing_retry(native, monkeypatch):
    from robodojo_runtime import native_articulation_rebind
    unstable = install_unstable_error(monkeypatch)
    config = {'random': True, 'task_name': 'fill_egg_holder', 'native_benchmark_episode_stream': True,
              'layout_rng_seed': 128, 'native_benchmark_stability_attempts': 8,
              'native_benchmark_articulation_rebind': True, 'native_benchmark_articulation_readback': False}
    _enable_native_benchmark(native, config)
    calls=[]
    def setup():
        calls.append(1)
        if len(calls)==1:raise unstable('injected retry')
    def forbidden(_):raise AssertionError('timing path must not perform readback')
    monkeypatch.setattr(native_articulation_rebind,'snapshot',forbidden)
    native.env.setup_scene=setup
    native.reset()
    topology=native.world_topology()[0]
    assert [x['status'] for x in topology['native_reset_attempts']]==['rejected','accepted']
    assert topology['native_articulation_binding']=='fill-egg-existing-holder-v1'
    assert 'native_articulation_snapshot' not in topology
    assert 'native_articulation_retry_snapshots' not in topology
    assert native._native_benchmark_retry_snapshots==[]
    with pytest.raises(ValueError,match='readback'):
        bridge._native_benchmark_stream(dict(config,native_benchmark_articulation_readback='no'),1)
    with pytest.raises(ValueError,match='readback'):
        bridge._native_benchmark_stream(dict(config,native_benchmark_articulation_rebind=False),1)


def test_native_benchmark_draws_match_real_direct_reset_and_metadata(native, monkeypatch):
    from robodojo_runtime import shared_world

    config = {"task_name": "general_pickup", "random": True,
              "native_benchmark_episode_stream": True, "layout_rng_seed": 128,
              "layout_rng_lane_offset": 9}
    _enable_native_benchmark(native, config)
    world = object.__new__(shared_world.SharedWorld)
    world.env = SimpleNamespace(sim=object(), num_envs=1, seed_manager=native.env.seed_manager)
    world._closed, world._usable = False, True
    world._initialized, world._terminated, world._truncated, world._last_obs = (
        [False], [False], [False], [None]
    )
    world._layout_rngs = shared_world._layout_rngs(config, 1)
    world._catalog = SimpleNamespace(validate=lambda layout: None)
    world.random = True
    world.task_config = {"shared_world_reset_mode": "reset_dr_fast"}
    applied = []
    world._apply_reset = lambda lanes, layouts, seeds, states, *, layout_ids: applied.append(
        (lanes, layouts, seeds, states, layout_ids)
    )

    for episode in range(5):
        native.reset(999)  # reset argument is not the random simulation seed
        world.reset([0], [999])
        metadata = native.world_topology()[0]["lane_episodes"][0]
        direct = world._episode_metadata[0]
        assert {k: metadata[k] for k in ("layout_id", "sim_seed")} == direct
        assert metadata["episode_index"] == episode
        assert metadata["layout_file_id"] == 3 * direct["layout_id"] + 7
        assert native.env._episode_layout_ids == {0: metadata["layout_file_id"]}
        assert native.env.env_seeds == [direct["sim_seed"]]
        assert applied[-1] == ([0], [{"template": direct["layout_id"]}],
                               [direct["sim_seed"]], None, [direct["layout_id"]])
        info = native.step(np.zeros((1, 14)))[-1]
        assert all(info[k] == v for k, v in metadata.items())

    topology = native.world_topology()[0]
    assert (topology["pid"], topology["lanes"], topology["physics_tick"]) == (os.getpid(), 1, 500)
    assert topology["lane_action_counts"] == [1]
    assert topology["native_step_limit"] == 3
    assert topology["layout_inventory_size"] == 23 and topology["eval_seed"] == 4
    assert topology["physx_dynamics_override"] == 1
    assert topology["reset_mode"] == "native_task_reset" and topology["capture_mode"] == "render"
    assert topology["native_teardown_policy"] == "native-default"


def test_native_benchmark_failed_reset_is_not_retried_or_committed(native):
    config = {"random": True, "native_benchmark_episode_stream": True, "layout_rng_seed": 10}
    _enable_native_benchmark(native, config)
    before = native._native_benchmark_rng.getstate()

    class UnStableError(Exception):
        pass

    def unstable():
        raise UnStableError("unstable saved layout")

    native.env.setup_scene = unstable
    with pytest.raises(UnStableError) as exc:
        native.reset()
    assert native._native_benchmark_rng.getstate() == before
    detail = exc.value.robodojo_failure
    assert detail["state_invalid"] is True and detail["phase"] == "native_benchmark_reset"
    assert native.env.env_seeds == [detail["sim_seed"]]
    assert native.env._episode_layout_ids == {0: detail["layout_file_id"]}
    assert native._native_benchmark_episode is None
    for operation in (native.reset, native.get_obs, native.world_topology,
                      lambda: native.step(np.zeros((1, 14)))):
        with pytest.raises(RuntimeError, match="invalid after a failed reset"):
            operation()


def install_unstable_error(monkeypatch):
    from types import ModuleType

    class UnStableError(Exception):
        pass

    package = ModuleType("utils")
    package.__path__ = []
    module = ModuleType("utils.cluttered_generator")
    module.UnStableError = UnStableError
    monkeypatch.setitem(sys.modules, "utils", package)
    monkeypatch.setitem(sys.modules, "utils.cluttered_generator", module)
    return UnStableError


def test_native_benchmark_retries_unstable_with_full_draw_ledger(native, monkeypatch):
    from robodojo_runtime.shared_world import _layout_rngs

    unstable = install_unstable_error(monkeypatch)
    config = {"random": True, "native_benchmark_episode_stream": True,
              "layout_rng_seed": 128, "native_benchmark_stability_attempts": 8}
    _enable_native_benchmark(native, config)
    reference = _layout_rngs(config, 1)[0]
    draws = [(reference.randrange(23), reference.randrange(1_000_000_000)) for _ in range(4)]
    calls = []

    def setup_scene():
        calls.append((native.env.env_seeds[0], list(native.env.end_flag), list(native.env.take_action_cnt)))
        if len(calls) < 3:
            native.env.end_flag[0] = True
            native.env.take_action_cnt[0] = 20
            raise unstable("settle failed")

    native.env.setup_scene = setup_scene
    native.reset()
    top = native.world_topology()[0]
    attempts = top["native_reset_attempts"]
    assert [row["status"] for row in attempts] == ["rejected", "rejected", "accepted"]
    assert [(row["layout_id"], row["sim_seed"]) for row in attempts] == draws[:3]
    assert [row["layout_file_id"] for row in attempts] == [3 * row[0] + 7 for row in draws[:3]]
    assert [row["error"] for row in attempts] == ["UnStableError: settle failed"] * 2 + [None]
    assert all(row["elapsed_seconds"] >= 0 for row in attempts)
    assert all(flags == [False] and count == [0] for _, flags, count in calls)
    assert top["lane_episodes"][0]["layout_id"] == draws[2][0]
    assert top["lane_episodes"][0]["sim_seed"] == draws[2][1]
    assert top["lane_episodes"][0]["episode_index"] == 0
    expected = _layout_rngs(config, 1)[0]
    for _ in range(3):
        expected.randrange(23)
        expected.randrange(1_000_000_000)
    assert native._native_benchmark_rng.getstate() == expected.getstate()
    native.reset()
    top = native.world_topology()[0]
    assert len(top["native_reset_attempts"]) == 1
    assert top["lane_episodes"][0]["episode_index"] == 1
    assert (top["lane_episodes"][0]["layout_id"], top["lane_episodes"][0]["sim_seed"]) == draws[3]


def test_native_benchmark_retry_exhaustion_preserves_original_failure(native, monkeypatch):
    from robodojo_runtime.shared_world import _layout_rngs

    unstable = install_unstable_error(monkeypatch)
    config = {"random": True, "native_benchmark_episode_stream": True,
              "layout_rng_seed": 10, "native_benchmark_stability_attempts": 8}
    _enable_native_benchmark(native, config)
    calls = []
    def setup_scene():
        calls.append(native.env.env_seeds[0])
        raise unstable("settle failed")
    native.env.setup_scene = setup_scene
    with pytest.raises(unstable, match="settle failed") as exc:
        native.reset()
    attempts = exc.value.robodojo_failure["native_reset_attempts"]
    assert len(calls) == len(attempts) == 8
    assert all(row["status"] == "rejected" and row["error"] == "UnStableError: settle failed"
               for row in attempts)
    expected = _layout_rngs(config, 1)[0]
    draws = [(expected.randrange(23), expected.randrange(1_000_000_000)) for _ in range(8)]
    assert [(r["layout_id"], r["sim_seed"]) for r in attempts] == draws
    assert native._native_benchmark_rng.getstate() == expected.getstate()
    assert exc.value.robodojo_failure["state_invalid"] is True
    assert native._native_benchmark_episode is None
    with pytest.raises(RuntimeError, match="invalid after a failed reset"):
        native.reset()


@pytest.mark.parametrize("kind", ["other", "lookalike", "chained"])
def test_native_benchmark_never_retries_other_exceptions(native, monkeypatch, kind):
    unstable = install_unstable_error(monkeypatch)
    config = {"random": True, "native_benchmark_episode_stream": True,
              "layout_rng_seed": 10, "native_benchmark_stability_attempts": 8}
    _enable_native_benchmark(native, config)
    before = native._native_benchmark_rng.getstate()
    calls = []
    other_unstable = type("UnStableError", (Exception,), {})
    def setup_scene():
        calls.append(1)
        if kind == "other":
            raise ValueError("other failure")
        if kind == "lookalike":
            raise other_unstable("not source type")
        try:
            raise ValueError("underlying failure")
        except ValueError as cause:
            raise unstable("chained failure") from cause
    native.env.setup_scene = setup_scene
    with pytest.raises(Exception) as exc:
        native.reset()
    assert len(calls) == 1 and native._native_benchmark_rng.getstate() == before
    attempts = exc.value.robodojo_failure["native_reset_attempts"]
    assert len(attempts) == 1 and attempts[0]["status"] == "error"
    assert exc.value.robodojo_failure["state_invalid"] is True


@pytest.mark.parametrize("value", [True, 0, -1, 9, 1.0, None, "8"])
def test_native_benchmark_invalid_attempt_limits_are_rejected(value):
    config = {"random": True, "native_benchmark_episode_stream": True, "layout_rng_seed": 1,
              "native_benchmark_stability_attempts": value}
    with pytest.raises(ValueError, match="native_benchmark_stability_attempts"):
        bridge._native_benchmark_stream(config, 1)
    with pytest.raises(ValueError, match="requires native_benchmark_episode_stream"):
        bridge._native_benchmark_stream({"native_benchmark_stability_attempts": 8}, 1)


@pytest.mark.parametrize("changes, lanes", [
    ({"native_benchmark_episode_stream": "yes"}, 1),
    ({"random": False}, 1), ({"shared_world": True}, 1), ({}, 2),
    ({"layout_rng_seed": None}, 1), ({"layout_rng_seed": -1}, 1),
    ({"layout_rng_lane_offset": True}, 1), ({"shared_world_capture_mode": "zero_delay"}, 1),
])
def test_native_benchmark_rejects_invalid_config(changes, lanes):
    config = {"random": True, "native_benchmark_episode_stream": True, "layout_rng_seed": 1}
    with pytest.raises(ValueError):
        bridge._native_benchmark_stream({**config, **changes}, lanes)
    assert bridge._native_benchmark_stream({}, 1) is None


def test_vector_topology_native_is_opt_in(native, monkeypatch):
    monkeypatch.setattr(bridge, "_check_asset_profiles", lambda config: None)
    monkeypatch.setattr(bridge, "NativeEnv", lambda config: native)
    config = {"random": True, "native_benchmark_episode_stream": True,
              "layout_rng_seed": 10, "task_name": "general_pickup"}
    _enable_native_benchmark(native, config)
    vector = bridge.VectorEnv(config, 1, [0])
    assert vector.world_topology()[0]["lane_episodes"] == [None]
    vector.reset()
    assert vector.world_topology()[0]["lane_episodes"][0]["episode_index"] == 0
    default = bridge.VectorEnv({"task_name": "general_pickup"}, 1, [0])
    with pytest.raises(RuntimeError, match="shared_world=True"):
        default.world_topology()


def test_observations_preserve_calibration(native):
    obs = native.get_obs()
    assert obs["full_image"].shape == (2, 3, 3)
    assert obs["state"].shape == (14,)
    assert obs["state"].dtype == np.float32
    assert obs["instruction"] == "Pick the object."
    for camera in obs["vision"].values():
        np.testing.assert_array_equal(camera["intrinsic_matrix"], np.eye(3))
        np.testing.assert_array_equal(camera["extrinsic_matrix"], np.eye(4))


def test_chunk_latches_terminal_and_scales_grippers(native):
    actions = np.zeros((50, 14))
    actions[:, 12:] = [1.0, 0.0]
    obs, reward, terminated, truncated, info = native.step(actions)
    assert reward == 0.5 and terminated and not truncated
    assert info["executed_steps"] == 2
    controls = [
        event[2] for event in native.events if isinstance(event, tuple) and event[0] == "action"
    ]
    assert len(controls) == 2
    assert controls[0]["left_ee_joint_state"]["position"] == [0.04, -0.04]
    assert controls[0]["right_ee_joint_state"]["position"] == [0.04, -0.04]
    result = native.step(actions)
    assert result[0] is obs and result[1] == 0 and result[-1]["executed_steps"] == 0
    native.reset(0)
    assert not native._terminated


def test_truncation_and_eval_fair_never_read_reward(native):
    native.env.is_success = lambda **kw: False
    assert native.step(np.zeros((50, 14)))[3]
    native.reset(0)
    native.env.reward_manager.get_reward = lambda **kw: pytest.fail("reward read")
    action = dict(zip(bridge.JOINT_KEYS, (np.zeros(6), np.zeros(6), [0], [1])))
    for _ in range(3):
        native.apply_action(action, eval_fair=True)
    with pytest.raises(RuntimeError, match="budget"):
        native.apply_action(action, eval_fair=True)


def test_close_order_even_if_capture_fails(native, monkeypatch):
    events = []
    native.env.sim = SimpleNamespace(close=lambda: events.append("scene"))
    native.app = SimpleNamespace(close=lambda: events.append("app"))

    def fail_capture():
        events.append("capture")
        raise RuntimeError("failed to release a camera")

    monkeypatch.setattr(native, "_close_capture_manager", fail_capture)
    monkeypatch.setattr(native, "_stop_replicator", lambda: events.append("replicator"))
    with pytest.raises(RuntimeError, match="failed to release a camera"):
        native.close(False)
    native.close()
    assert events == ["capture", "replicator", "app"]


@pytest.mark.parametrize("fail_capture", [False, True])
@pytest.mark.parametrize("headless", [False, True])
def test_native_benchmark_opt_in_fast_close_still_cleans_scene(native, monkeypatch, fail_capture, headless):
    events = []
    native.task_config = {"native_benchmark_episode_stream": True, "native_benchmark_fast_close": True,
                          "headless": headless}
    native._native_benchmark_rng = object()
    native.env.sim = SimpleNamespace(close=lambda: events.append("scene"))
    native.app = SimpleNamespace(close=lambda **kw: events.append(("app", kw)))
    def capture():
        events.append("capture")
        if fail_capture:
            raise RuntimeError("capture failed")
    monkeypatch.setattr(native, "_close_capture_manager", capture)
    monkeypatch.setattr(native, "_stop_replicator", lambda **kw: events.append(("replicator", kw)))
    monkeypatch.setattr(native, "_close_headless_stage_window", lambda: events.append("stage_window"))
    if fail_capture:
        with pytest.raises(RuntimeError, match="capture failed"):
            native.close(False)
    else:
        native.close(False)
    native.close(False)
    assert events == ["capture", ("replicator", {"wait": False})] + (["stage_window"] if headless else []) + ["scene",
                      ("app", {"wait_for_replicator": False})]


def test_candidate_nonblocking_close_is_scoped_and_releases_scene(native, monkeypatch):
    events = []
    native.task_config = {"shared_world": False}
    native._candidate_nonblocking_close = True
    native.env.sim = SimpleNamespace(close=lambda: events.append("scene"))
    native.app = SimpleNamespace(close=lambda **kw: events.append(("app", kw)))
    monkeypatch.setattr(native, "_close_capture_manager", lambda: events.append("capture"))
    monkeypatch.setattr(native, "_stop_replicator", lambda **kw: events.append(("replicator", kw)))
    native.close(False)
    assert events == ["capture", ("replicator", {"wait": False}), "scene",
                      ("app", {"wait_for_replicator": False})]
    with pytest.raises(ValueError, match="requires fast_shutdown"):
        bridge.NativeEnv({}, candidate_nonblocking_close=True)


def test_headless_stage_window_failure_still_closes_scene_and_app(native, monkeypatch):
    events=[]
    native.task_config={'native_benchmark_fast_close':True,'headless':True}
    native._native_benchmark_rng=object()
    native.env.sim=SimpleNamespace(close=lambda:events.append('scene'))
    native.app=SimpleNamespace(close=lambda **kw:events.append('app'))
    monkeypatch.setattr(native,'_close_capture_manager',lambda:None)
    monkeypatch.setattr(native,'_stop_replicator',lambda **kw:None)
    def fail():events.append('window');raise RuntimeError('window shutdown failed')
    monkeypatch.setattr(native,'_close_headless_stage_window',fail)
    with pytest.raises(RuntimeError,match='window shutdown failed'):native.close(False)
    assert events==['window','scene','app']


def test_headless_stage_window_and_scene_errors_preserve_both(native, monkeypatch):
    native.task_config={'native_benchmark_fast_close':True,'headless':True};native._native_benchmark_rng=object()
    def fail_window():raise RuntimeError('window shutdown failed')
    def fail_scene():raise ValueError('scene shutdown failed')
    native.env.sim=SimpleNamespace(close=fail_scene);native.app=SimpleNamespace(close=lambda **kw:None)
    monkeypatch.setattr(native,'_close_capture_manager',lambda:None)
    monkeypatch.setattr(native,'_stop_replicator',lambda **kw:None)
    monkeypatch.setattr(native,'_close_headless_stage_window',fail_window)
    with pytest.raises(ValueError,match='scene shutdown failed') as exc:native.close(False)
    assert isinstance(exc.value.__context__,RuntimeError) and str(exc.value.__context__)=='window shutdown failed'


@pytest.mark.parametrize('initial,disable_works', [(False,True),(True,True),(True,False)])
def test_headless_stage_window_helper_checks_extension_state(monkeypatch, initial, disable_works):
    from types import ModuleType
    state={'enabled':initial,'calls':[]}
    class Manager:
        def is_extension_enabled(self,name):
            assert name=='omni.kit.window.stage';return state['enabled']
        def set_extension_enabled_immediate(self,name,value):
            state['calls'].append((name,value))
            if disable_works:state['enabled']=value
    omni=ModuleType('omni');kit=ModuleType('omni.kit');app=ModuleType('omni.kit.app')
    app.get_app=lambda:SimpleNamespace(get_extension_manager=lambda:Manager())
    omni.kit=kit;kit.app=app
    for name,module in [('omni',omni),('omni.kit',kit),('omni.kit.app',app)]:monkeypatch.setitem(sys.modules,name,module)
    if initial and not disable_works:
        with pytest.raises(RuntimeError,match='stage window'):bridge.NativeEnv._close_headless_stage_window()
    else:bridge.NativeEnv._close_headless_stage_window()
    assert state['calls']==([('omni.kit.window.stage',False)] if initial else [])


def test_headless_stage_window_failure_still_closes_scene_and_app(native, monkeypatch):
    events=[]
    native.task_config={'native_benchmark_fast_close':True,'headless':True}
    native._native_benchmark_rng=object()
    native.env.sim=SimpleNamespace(close=lambda:events.append('scene'))
    native.app=SimpleNamespace(close=lambda **kw:events.append('app'))
    monkeypatch.setattr(native,'_close_capture_manager',lambda:None)
    monkeypatch.setattr(native,'_stop_replicator',lambda **kw:None)
    def fail():events.append('window');raise RuntimeError('window shutdown failed')
    monkeypatch.setattr(native,'_close_headless_stage_window',fail)
    with pytest.raises(RuntimeError,match='window shutdown failed'):native.close(False)
    assert events==['window','scene','app']


def test_headless_stage_window_and_scene_errors_preserve_both(native, monkeypatch):
    native.task_config={'native_benchmark_fast_close':True,'headless':True};native._native_benchmark_rng=object()
    def fail_window():raise RuntimeError('window shutdown failed')
    def fail_scene():raise ValueError('scene shutdown failed')
    native.env.sim=SimpleNamespace(close=fail_scene);native.app=SimpleNamespace(close=lambda **kw:None)
    monkeypatch.setattr(native,'_close_capture_manager',lambda:None)
    monkeypatch.setattr(native,'_stop_replicator',lambda **kw:None)
    monkeypatch.setattr(native,'_close_headless_stage_window',fail_window)
    with pytest.raises(ValueError,match='scene shutdown failed') as exc:native.close(False)
    assert isinstance(exc.value.__context__,RuntimeError) and str(exc.value.__context__)=='window shutdown failed'


@pytest.mark.parametrize('initial,disable_works', [(False,True),(True,True),(True,False)])
def test_headless_stage_window_helper_checks_extension_state(monkeypatch, initial, disable_works):
    from types import ModuleType
    state={'enabled':initial,'calls':[]}
    class Manager:
        def is_extension_enabled(self,name):
            assert name=='omni.kit.window.stage';return state['enabled']
        def set_extension_enabled_immediate(self,name,value):
            state['calls'].append((name,value))
            if disable_works:state['enabled']=value
    omni=ModuleType('omni');kit=ModuleType('omni.kit');app=ModuleType('omni.kit.app')
    app.get_app=lambda:SimpleNamespace(get_extension_manager=lambda:Manager())
    omni.kit=kit;kit.app=app
    for name,module in [('omni',omni),('omni.kit',kit),('omni.kit.app',app)]:monkeypatch.setitem(sys.modules,name,module)
    if initial and not disable_works:
        with pytest.raises(RuntimeError,match='stage window'):bridge.NativeEnv._close_headless_stage_window()
    else:bridge.NativeEnv._close_headless_stage_window()
    assert state['calls']==([('omni.kit.window.stage',False)] if initial else [])


def test_headless_stage_window_failure_still_closes_scene_and_app(native, monkeypatch):
    events=[]
    native.task_config={'native_benchmark_fast_close':True,'headless':True}
    native._native_benchmark_rng=object()
    native.env.sim=SimpleNamespace(close=lambda:events.append('scene'))
    native.app=SimpleNamespace(close=lambda **kw:events.append('app'))
    monkeypatch.setattr(native,'_close_capture_manager',lambda:None)
    monkeypatch.setattr(native,'_stop_replicator',lambda **kw:None)
    def fail():events.append('window');raise RuntimeError('window shutdown failed')
    monkeypatch.setattr(native,'_close_headless_stage_window',fail)
    with pytest.raises(RuntimeError,match='window shutdown failed'):native.close(False)
    assert events==['window','scene','app']


def test_headless_stage_window_and_scene_errors_preserve_both(native, monkeypatch):
    native.task_config={'native_benchmark_fast_close':True,'headless':True};native._native_benchmark_rng=object()
    def fail_window():raise RuntimeError('window shutdown failed')
    def fail_scene():raise ValueError('scene shutdown failed')
    native.env.sim=SimpleNamespace(close=fail_scene);native.app=SimpleNamespace(close=lambda **kw:None)
    monkeypatch.setattr(native,'_close_capture_manager',lambda:None)
    monkeypatch.setattr(native,'_stop_replicator',lambda **kw:None)
    monkeypatch.setattr(native,'_close_headless_stage_window',fail_window)
    with pytest.raises(ValueError,match='scene shutdown failed') as exc:native.close(False)
    assert isinstance(exc.value.__context__,RuntimeError) and str(exc.value.__context__)=='window shutdown failed'


@pytest.mark.parametrize('initial,disable_works', [(False,True),(True,True),(True,False)])
def test_headless_stage_window_helper_checks_extension_state(monkeypatch, initial, disable_works):
    from types import ModuleType
    state={'enabled':initial,'calls':[]}
    class Manager:
        def is_extension_enabled(self,name):
            assert name=='omni.kit.window.stage';return state['enabled']
        def set_extension_enabled_immediate(self,name,value):
            state['calls'].append((name,value))
            if disable_works:state['enabled']=value
    omni=ModuleType('omni');kit=ModuleType('omni.kit');app=ModuleType('omni.kit.app')
    app.get_app=lambda:SimpleNamespace(get_extension_manager=lambda:Manager())
    omni.kit=kit;kit.app=app
    for name,module in [('omni',omni),('omni.kit',kit),('omni.kit.app',app)]:monkeypatch.setitem(sys.modules,name,module)
    if initial and not disable_works:
        with pytest.raises(RuntimeError,match='stage window'):bridge.NativeEnv._close_headless_stage_window()
    else:bridge.NativeEnv._close_headless_stage_window()
    assert state['calls']==([('omni.kit.window.stage',False)] if initial else [])


def test_native_benchmark_topology_reports_fast_close(native):
    config = {"random": True, "native_benchmark_episode_stream": True, "layout_rng_seed": 10,
              "native_benchmark_fast_close": True}
    _enable_native_benchmark(native, config)
    native.reset()
    assert native.world_topology()[0]["native_teardown_policy"] == "benchmark-fast-close-v1"


@pytest.mark.parametrize("config", [
    {"native_benchmark_fast_close": True},
    {"native_benchmark_episode_stream": True, "native_benchmark_fast_close": "true"},
])
def test_native_benchmark_fast_close_requires_explicit_mode(config):
    with pytest.raises(ValueError, match="native_benchmark_fast_close"):
        bridge._native_benchmark_stream(config, 1)


@pytest.mark.parametrize("eval_seed", [None, 0, 1, 2])
def test_launch_precedes_simulator_import(monkeypatch, tmp_path, eval_seed):
    events = []

    class Launcher:
        @staticmethod
        def add_app_launcher_args(parser):
            pass

        def __init__(self, args):
            assert args.enable_cameras and "isaacsim.sensors.camera" in args.kit_args
            events.append("launch")
            self.app = SimpleNamespace(close=lambda: None)

    monkeypatch.setitem(sys.modules, "isaaclab.app", SimpleNamespace(AppLauncher=Launcher))

    def create(config, app):
        assert events == ["launch", "config"]
        assert os.environ["ROBODOJO_ROOT"] == str(tmp_path)
        return native_scene()[0]

    monkeypatch.setitem(
        sys.modules, "src.collect_client.collect_env", SimpleNamespace(create_collect_env=create)
    )
    def build(args):
        assert args.eval_seed == (eval_seed if eval_seed is not None else 0)
        events.append("config")

    monkeypatch.setattr(bridge, "_build_env_cfg", build)
    monkeypatch.setenv("ROBODOJO_ASSETS_ROOT", str(tmp_path / "data"))
    monkeypatch.setenv("ROBODOJO_SOURCE_ROOT", str(tmp_path))
    config = {"task_name": "pick"}
    if eval_seed is not None:
        config["eval_seed"] = eval_seed
    bridge.NativeEnv(config)
    assert events == ["launch", "config"]


def test_vector_partial_reset_validation_and_global_seed_index(monkeypatch):
    class Slot:
        def __init__(self, cfg):
            self.native = object.__new__(bridge.NativeEnv)
            self.native.env, self.events = native_scene()
            self.native.task_config = {}
            self.native.action_dims = (6, 6, 1, 1)
            self.native.random = False
            self.native._terminated = self.native._truncated = False
            self.native._last_obs = None
            self.closed = []

        def call(self, method, *args):
            return getattr(self.native, method)(*args)

        def close(self, clear_cache):
            self.closed.append(clear_cache)

    monkeypatch.setattr(bridge, "_RemoteEnv", Slot)
    env = bridge.VectorEnv({"task_name": "pick"}, 2, [0, 1])
    env.reset()
    env.step(np.zeros((2, 1, 14)))
    env.reset(env_idx=[1], env_seeds=[7, 8])
    assert env.envs[0].native.env.take_action_cnt == [1]
    assert env.envs[1].native.env.take_action_cnt == [0]
    assert env.env_seeds == [0, 8]
    parts = {k: np.zeros((2, 1, w)) for k, w in zip(bridge.JOINT_KEYS, (6, 6, 1, 1))}
    obs, rewards, terminated, truncated, infos = env.step(parts)
    assert rewards.shape == terminated.shape == truncated.shape == (2,)
    assert len(obs) == len(infos) == 2
    for bad in (np.zeros((2, 0, 14)), np.zeros((1, 2, 14)), np.full((2, 1, 14), np.nan)):
        with pytest.raises(ValueError):
            env.step(bad)
    with pytest.raises(ValueError):
        env.reset(env_idx=[1], env_seeds=[9])
    with pytest.raises(IndexError):
        env.reset(env_idx=[2])
    env.close(False)
    env.close()
    assert [slot.closed for slot in env.envs] == [[False], [False]]


@pytest.mark.parametrize("eval_seed", [None, 0, 1, 2])
def test_config_keeps_native_camera_and_pipeline_settings(monkeypatch, tmp_path, eval_seed):
    from pathlib import Path

    import yaml

    from robodojo_runtime import VENDORED_SOURCE_ROOT

    root = VENDORED_SOURCE_ROOT
    monkeypatch.setitem(
        sys.modules,
        "env.global_configs",
        SimpleNamespace(
            BENCHMARK="RoboDojo",
            ROOT_DIR=str(root),
            ENV_CONFIG_PATH=str(root / "env_cfg"),
        ),
    )

    def load_yaml(path):
        with Path(path).open() as stream:
            return yaml.safe_load(stream) or {}

    monkeypatch.setitem(sys.modules, "utils.load_file", SimpleNamespace(load_yaml=load_yaml))
    calls = []

    def randomize(cfg):
        calls.append("randomization")
        return cfg

    def process(cfg, *, task_name):
        calls.append(task_name)
        return cfg, None

    monkeypatch.setitem(
        sys.modules,
        "utils.pipeline_utils",
        SimpleNamespace(
            process_config=process,
            process_randomization=randomize,
            resolve_random_task_num_envs=lambda task, count, sim: count,
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "task.RoboDojo.task_registry",
        SimpleNamespace(
            task_config_path=lambda directory, name: Path(directory) / f"{name}.yml",
        ),
    )
    args = SimpleNamespace(
            task="fill_pen_holder",
            env_cfg_type="arx_x5",
            num_envs=1,
            cuda_device=0,
            save_dir=str(tmp_path),
        )
    if eval_seed is not None:
        args.eval_seed = eval_seed
    cfg = bridge._build_env_cfg(args)
    assert calls == ["randomization", "fill_pen_holder"]
    assert cfg.collect_cfg.save_dir == str(tmp_path)
    assert cfg.collect_cfg.seed == cfg.eval_cfg.seed == (eval_seed if eval_seed is not None else 0)
    assert cfg.collect_cfg.num_envs == cfg.sim.scene.num_envs == 1
    assert cfg.sim.seed == [0]
    assert cfg.camera.default_frequency == 25
    assert cfg.collect_cfg.observation.vision.depth
    assert cfg.collect_cfg.observation.vision.intrinsic_matrix
    assert cfg.collect_cfg.observation.vision.extrinsic_matrix
    for name in ("common", "cam_head", "cam_left_wrist", "cam_right_wrist"):
        assert cfg.camera.annotator[name].distance_to_image_plane_capture.device == "cpu"


def test_seed_checks_and_optional_ee_grippers(native):
    def layout(seed):
        if seed != 2:
            raise ValueError("missing layout")
        return {}

    native.env.seed_manager.get_seed_scene_info = layout
    assert native.check_seeds([2, 1, -1]) == [True, False, False]
    native.random = True
    assert native.check_seeds([0, 999999999, -1, 1000000000]) == [True, True, False, False]
    poses = {f"{arm}_ee_pose": [0, 0, 1, 1, 0, 0, 0] for arm in ("left", "right")}
    native.env.robot_manager.solve_ik = lambda **kw: {"status": "Success", "joint_value": [0] * 6}
    native.apply_action(poses, "ee")
    control = native.events[-1][2]
    assert set(control) == {"left_arm_joint_state", "right_arm_joint_state"}
    with pytest.raises(ValueError, match="finite"):
        native.apply_action({**poses, "left_ee_pose": [float("nan")] * 7}, "ee")


def test_worker_reports_errors_and_closes_on_eof(monkeypatch):
    import multiprocessing
    import threading

    events = []

    class Native:
        def __init__(self, config):
            events.append(config)

        def reset(self, seed):
            raise ValueError("bad seed")

        def close(self, clear_cache):
            events.append(("close", clear_cache))

    monkeypatch.setattr(bridge, "NativeEnv", Native)
    owner, child = multiprocessing.Pipe()
    thread = threading.Thread(target=bridge._worker, args=(child, {"task_name": "pick"}))
    thread.start()
    try:
        assert owner.poll(5) and owner.recv() == (True, None)
        owner.send(("reset", (9,)))
        assert owner.poll(5)
        ok, error = owner.recv()
        assert not ok and "ValueError: bad seed" in error
    finally:
        owner.close()
        thread.join(5)
    assert not thread.is_alive()
    assert events == [{"task_name": "pick"}, ("close", False)]


@pytest.mark.parametrize('readback_fails', [False, True])
def test_holder_retry_readback_never_changes_native_retry(native, monkeypatch, readback_fails):
    from robodojo_runtime import native_articulation_rebind
    unstable = install_unstable_error(monkeypatch)
    config = {'random': True, 'task_name': 'fill_egg_holder', 'native_benchmark_episode_stream': True,
              'layout_rng_seed': 128, 'native_benchmark_stability_attempts': 8,
              'native_benchmark_articulation_rebind': True}
    _enable_native_benchmark(native, config)
    calls = []
    def setup_scene():
        calls.append(1)
        if len(calls)==1: raise unstable('settle failed')
    def snapshot(env):
        if readback_fails: raise ValueError('readback incomplete')
        return {'prim_path':'/holder','physics_tick':12}
    monkeypatch.setattr(native_articulation_rebind, 'snapshot', snapshot)
    native.env.setup_scene=setup_scene
    native.reset()
    assert len(calls)==2
    assert [x['status'] for x in native._native_benchmark_attempts]==['rejected','accepted']
    assert len(native._native_benchmark_retry_snapshots)==1
    item=native._native_benchmark_retry_snapshots[0]
    assert item['layout_id']==native._native_benchmark_attempts[0]['layout_id']
    assert item['observer_elapsed_seconds']>=0
    if readback_fails:
        assert item['snapshot'] is None and 'readback incomplete' in item['error']
    else:
        assert item['snapshot']['prim_path']=='/holder' and item['error'] is None
