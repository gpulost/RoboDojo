from queue import Queue
import random
from types import SimpleNamespace as NS

import numpy as np
import pytest

from robodojo_runtime import shared_world, topology_audit as audit
from robodojo_runtime.layout_pool import fixture_key


class Transform:
    def __init__(self):
        self.position = np.ones(3)
        self.rotation = np.array([1., 0., 0., 0.])
        self.visible = True

    def get_local_pose(self):
        return self.position, self.rotation

    def get_visibility(self):
        return self.visible


@pytest.fixture
def example(monkeypatch):
    key = fixture_key({"default": "tile"})
    xforms = [Transform(), Transform()]
    bindings = NS(objects=[{}, {}], active=[set(), set()], active_fixtures=[{"Table": key}, {"Table": key}],
                  fixtures=[{("Table", key): (None, None, [(x, x.position.copy(), x.rotation.copy())], 0)}
                            for x in xforms], _array=np.asarray)
    particles = [np.array([1., 2., 3.]), np.array([4., 5., 6.])]
    bindings.snapshot = lambda lane: {("object", 0): particles[lane]}
    queues = [NS(control_seq=Queue()), NS(control_seq=Queue())]
    for q in queues:
        q.is_empty = q.control_seq.empty
    ctrl = NS(control_queue=queues, prev_control=[{}, {}])
    rewards = NS(check_list=[[1], [2]], func_parser=NS(pre_state=[{}, {}]))
    desc = NS(instruction=[["a"], ["b"]], templates=[["a"], ["b"]])
    robots = NS(control_manager=ctrl, robot_origin_endpose=[{}, {}], robot_init_joint=[{}, {}])
    recorder = NS(_visions={}, _states={}, _actions={}, _meta={})
    env = NS(num_envs=2, scene_manager=NS(shared_layouts=bindings), reward_manager=rewards, traj_recorder=recorder,
             obs_manager=NS(instruction=["a", "b"], desc_manager=desc), robot_manager=robots,
             traj={"arm": [[], []]}, success=[True, True], end_flag=[False, False],
             take_action_cnt=[0, 0], current_env_seed_map={0: 2, 1: 3}, env_seeds=[2, 3])
    world = NS(env=env, _initialized=[True, True], _terminated=[False, False], _truncated=[False, False],
               _episode_metadata=[None, None], _last_obs=[None, None], _layout_rngs=[random.Random(2), random.Random(3)])
    monkeypatch.setattr(shared_world, "_export_state", lambda env, lane: ({}, [np.ones(2)], [np.zeros(2)]))
    return world, particles, xforms


def test_repeated_peer_coverage_and_read_only_digests(example):
    world, particles, xforms = example
    before = audit.lane_state(world, 1)
    assert set(before["digests"]) == {"rigid", "nonrigid", "robot", "camera", "reward", "controller",
                                     "fixtures", "rng", "task", "observation"}
    layout = {"Table": {"default": "tile"}}
    counter = audit.global_rng_state()
    for _ in range(2):
        result = audit.finish_reset(world, [0], [layout], {1: before}, counter)
        assert result["peers_unchanged"] and result["restored_verified"]
        assert audit.lane_state(world, 1) == before
    world.env.traj["arm"][0].append("selected")
    assert audit.lane_state(world, 1) == before
    particles[1][0] += 1
    with pytest.raises(RuntimeError, match="peer lane 1.*nonrigid"):
        audit.finish_reset(world, [0], [layout], {1: before}, counter)
    particles[1][0] -= 1
    xforms[0].visible = False
    with pytest.raises(RuntimeError, match="Fixture visibility"):
        audit.finish_reset(world, [0], [layout], {1: before}, counter)


def test_detects_controller_reward_rng_and_task_changes(example):
    world, _, _ = example
    before = audit.lane_state(world, 1)
    world.env.robot_manager.control_manager.control_queue[1].control_seq.put(NS(control_info_dict={"x": 1}))
    world.env.reward_manager.check_list[1].append(9)
    world.env.take_action_cnt[1] += 1
    world._layout_rngs[1].random()
    actual = audit.lane_state(world, 1)
    assert {k for k in before["digests"] if before["digests"][k] != actual["digests"][k]} == {
        "controller", "reward", "rng", "task"
    }
    earlier = {**audit.global_rng_state(), "numpy": "different"}
    with pytest.raises(RuntimeError, match="process RNGs: numpy"):
        audit.finish_reset(world, [], [], {}, earlier)


def test_authored_particle_flags_and_transform_readback(monkeypatch):
    pxr = pytest.importorskip("pxr")
    from pxr import Gf, Sdf, Usd, UsdGeom

    monkeypatch.setattr(pxr, "PhysxSchema", NS(PhysxParticleAPI=lambda prim:
        NS(GetParticleEnabledAttr=lambda: prim.GetAttribute("particleEnabled"))), raising=False)
    stage = Usd.Stage.CreateInMemory()
    inst = UsdGeom.PointInstancer.Define(stage, "/Fluid")
    inst.AddOrientOp().Set(Gf.Quatf(1.0))
    inst.AddScaleOp().Set((1., 1., 1.))
    enabled = inst.GetPrim().CreateAttribute("particleEnabled", Sdf.ValueTypeNames.Bool)
    enabled.Set(True)
    obj = NS(point_instancer=inst, init_ori=np.array([1., 0., 0., 0.]), init_scale=[1., 1., 1.],
             visual_scale=np.ones(3))
    slot = ("Fluid", "example")
    bindings = NS(objects=[{slot: (None, obj, 0)}], active=[{slot}])
    audit._particle_state(bindings, 0, verify=True)
    inst.GetPrim().GetAttribute("xformOp:scale").Set((2., 1., 1.))
    with pytest.raises(RuntimeError, match="Fluid orientation or scale"):
        audit._particle_state(bindings, 0, verify=True)
    bindings.active[0].clear()
    with pytest.raises(RuntimeError, match="Particle enable state"):
        audit._particle_state(bindings, 0, verify=True)
    enabled.Set(False)
    audit._particle_state(bindings, 0, verify=True)


def test_shared_piece_cell_trajectories_are_not_indexed_by_lane(example):
    world, _, _ = example

    def action(piece, cell):
        return {"status": "Success", "position": np.array([[piece, cell]], dtype=np.float32),
                "velocity": np.zeros((1, 2), dtype=np.float32)}

    world.env.traj = [[{"arm": action(piece, cell), "eef": action(piece, cell)} for cell in range(9)]
                      for piece in range(4)]
    before = [audit.lane_state(world, lane) for lane in range(2)]
    world.env.traj[3][8]["arm"]["velocity"][0, 1] = 1
    after = [audit.lane_state(world, lane) for lane in range(2)]
    for lane in range(2):
        assert after[lane]["digests"]["task"] != before[lane]["digests"]["task"]
        assert after[lane]["unsupported"] == before[lane]["unsupported"]
    world.env.traj[0][0]["arm"]["opaque"] = object()
    assert "opaque value builtins.object" in audit.lane_state(world, 0)["unsupported"]
