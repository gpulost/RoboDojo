"""Compare published PhysX cloth particles in the solver's mesh frame."""
import numpy as np


def verify_particle_placement(path, rest_points, saved_frame, points, current_frame):
    if points.shape != rest_points.shape:
        raise RuntimeError(f"Cloth point count differs for {path}: {points.shape} vs {rest_points.shape}")
    world = rest_points @ saved_frame[:3, :3] + saved_frame[3, :3]
    expected = (world - current_frame[3, :3]) @ np.linalg.inv(current_frame[:3, :3])
    # Point coordinates are float32. The solver may publish near 1000 m in
    # its parking frame even when the particles are at the active table.
    magnitude = np.maximum(1., np.maximum(np.abs(points), np.abs(expected)))
    tolerance = 2 * np.spacing(magnitude.astype(np.float32)) + 1e-5
    errors = np.abs(points - expected)
    if not np.all(errors <= tolerance):
        vertex, axis = np.unravel_index(np.argmax(errors / tolerance), errors.shape)
        raise RuntimeError(f"PhysX cloth particles failed to reach saved world pose for {path}, "
                           f"point {vertex}, axis {axis}: actual={points[vertex, axis]}, "
                           f"expected={expected[vertex, axis]}, native_precision={tolerance[vertex, axis]}")
