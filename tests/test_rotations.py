import numpy as np
import pytest

from robodojo_runtime.rotations import ROTATION_TOLERANCE_RAD, rotation_error_radians


def test_near_identity_gpu_float_reconstruction_and_sign():
    expected = np.array([0.99999872, 0., 0., -0.001599998])
    actual = np.array([0.99999875, 0., 0., -0.001582212], dtype=np.float32)
    assert rotation_error_radians(actual, expected) < ROTATION_TOLERANCE_RAD
    assert rotation_error_radians(-actual, expected) < ROTATION_TOLERANCE_RAD
    assert rotation_error_radians([1., 0., 0., 0.], expected) > ROTATION_TOLERANCE_RAD


@pytest.mark.parametrize("bad", ([0., 0., 0., 0.], [np.nan, 0., 0., 0.], [1., 0., 0.]))
def test_rejects_invalid_orientation(bad):
    with pytest.raises(ValueError):
        rotation_error_radians(bad, [1., 0., 0., 0.])
