import numpy as np
import pytest
import torch

from robodojo_runtime.parked_articulation_readback import parked_readback


class Actor:
    def __init__(self, velocity):
        self.velocity = velocity
        self.env_origin = torch.tensor([2., 3., 4.])

    def get_linear_velocity(self):
        return self.velocity


def test_checks_both_sides_of_parking_and_records_tensor_velocity():
    actor = Actor(torch.tensor([0., 0., 0.], dtype=torch.float32))
    row = parked_readback(actor, 2, [2., 3., -1016.], 101, 100)
    assert row['offset'] == [0., 0., 0.] and row['linear_speed'] == 0.
    assert row['physics_ticks_since_park']==1 and row['readback_scope']=='post_write_echo_backend_unverified'
    for position in ([2., 3., -1016.06], [2., 3., -1015.94], [2.06, 3., -1016.]):
        with pytest.raises(ValueError, match='not parked'):
            parked_readback(actor, 2, position, 101, 100)
    actor.velocity = np.array([0., 0., -0.02])
    with pytest.raises(ValueError, match='speed'):
        parked_readback(actor, 2, [2., 3., -1016.], 101, 100)


def test_rejects_nonfinite_or_malformed_velocity():
    for velocity in ([0., np.nan, 0.], [0., 0.]):
        with pytest.raises(ValueError, match='Invalid'):
            parked_readback(Actor(velocity), 1, [2., 3., -1006.], 101, 100)


def test_rejects_tick_before_parking():
    with pytest.raises(ValueError,match='Invalid'):
        parked_readback(Actor([0.,0.,0.]),1,[2.,3.,-1006.],99,100)
