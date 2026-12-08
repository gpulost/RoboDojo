from types import SimpleNamespace as NS
import numpy as np
import pytest

from robodojo_runtime.fast_joint_audit import read_active_joints


def fixture():
    class View:
        prim_paths = ["/path/laptop"]
        def get_dof_positions(self): return np.array([[-1.0]])
        def get_dof_velocities(self): return np.array([[0.0]])
        def get_dof_position_targets(self): return np.array([[0.3]])
        def get_dof_velocity_targets(self): return np.array([[0.4]])
        def get_dof_actuation_forces(self): return np.array([[0.5]])
    actor = NS(_articulation_view=NS(_physics_view=View()), initial_joint_positions=np.array([-1.9]),
               get_joint_positions=lambda: np.array([-1.0]))
    slot = ("Articulation", "laptop", 0, "{}", 0)
    bindings = NS(objects=[{slot: (("/path/laptop", "laptop"), actor, 0)}], active=[{slot}])
    env = NS(sim=NS(sim=NS(current_time_step_index=10)))
    return env, bindings, actor


def test_readback_copies_both_views_and_does_not_step():
    env, bindings, actor = fixture()
    result = read_active_joints(env, bindings)
    assert result["tick_before"] == result["tick_after"] == 10
    assert result["actors"][0]["initial"] == [-1.9]
    assert result["actors"][0]["view_position"] == [-1.0]
    assert result["actors"][0]["view_prim_paths"] == ["/path/laptop"]
    assert result["actors"][0]["drives"]["actuation_forces"] == [0.5]
    actor.initial_joint_positions[0] = 3
    assert result["actors"][0]["initial"] == [-1.9]


def test_rejects_missing_view_or_nonfinite_values():
    env, bindings, actor = fixture()
    actor._articulation_view._physics_view = None
    with pytest.raises(RuntimeError, match="lacks"):
        read_active_joints(env, bindings)
    env, bindings, actor = fixture()
    actor.initial_joint_positions[0] = np.nan
    with pytest.raises(RuntimeError, match="Non-finite"):
        read_active_joints(env, bindings)
