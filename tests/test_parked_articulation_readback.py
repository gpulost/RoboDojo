import numpy as np
import pytest
import torch

from robodojo_runtime.parked_articulation_readback import parked_readback


class Actor:
    def __init__(self, velocity):
        self.velocity = velocity

    def get_linear_velocity(self):
        return self.velocity


def test_checks_both_sides_of_parking_and_records_tensor_velocity():
    actor = Actor(torch.tensor([0., 0., 0.], dtype=torch.float32))
    row = parked_readback(actor, 2, [0., 0., -1020.])
    assert row['offset'] == [0., 0., 0.] and row['linear_speed'] == 0.
    for position in ([0., 0., -1020.06], [0., 0., -1019.94], [0.06, 0., -1020.]):
        with pytest.raises(ValueError, match='not parked'):
            parked_readback(actor, 2, position)
    actor.velocity = np.array([0., 0., -0.02])
    with pytest.raises(ValueError, match='speed'):
        parked_readback(actor, 2, [0., 0., -1020.])


def test_rejects_nonfinite_or_malformed_velocity():
    for velocity in ([0., np.nan, 0.], [0., 0.]):
        with pytest.raises(ValueError, match='Invalid'):
            parked_readback(Actor(velocity), 1, [0., 0., -1010.])
