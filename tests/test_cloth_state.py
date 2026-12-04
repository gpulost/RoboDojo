import numpy as np
import pytest

from robodojo_runtime.cloth_state import verify_particle_placement


def test_verify_particles_in_different_native_and_saved_frames():
    points = np.array([[-.05, .12, .02966974], [.24, .07, .002]], dtype=np.float32)
    saved = np.eye(4)
    saved[3, :3] = [3.49, -.1, .829]
    solver = np.eye(4)
    solver[:3, :3] = [[0., 1., 0.], [-1., 0., 0.], [0., 0., 1.]]
    solver[3, :3] = [0., 0., -1020.]
    world = points + saved[3, :3]
    published = ((world - solver[3, :3]) @ solver[:3, :3].T).astype(np.float32)
    verify_particle_placement("cloth", points, saved, published, solver)
    stale_vertex = published.copy()
    stale_vertex[1, 2] += .01
    with pytest.raises(RuntimeError, match="point 1, axis 2"):
        verify_particle_placement("cloth", points, saved, stale_vertex, solver)
    with pytest.raises(RuntimeError, match="point count"):
        verify_particle_placement("cloth", points, saved, published[:1], solver)
