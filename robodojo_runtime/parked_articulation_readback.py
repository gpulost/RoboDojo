"""Check that a live inactive articulation remains near its parking point."""

import numpy as np


# Metres and metres/second. These are bounded diagnostic tolerances, not a
# claim that an additional parked actor is physically equivalent to no actor.
POSITION_TOLERANCE_M = 0.05
LINEAR_SPEED_TOLERANCE_M_S = 0.01


def parked_readback(obj, model, local_position):
    velocity = obj.get_linear_velocity()
    if hasattr(velocity, "detach"):
        velocity = velocity.detach().cpu().numpy()
    velocity = np.asarray(velocity, dtype=float).reshape(-1)
    position = np.asarray(local_position, dtype=float).reshape(-1)
    if position.shape != (3,) or velocity.shape != (3,) or not np.isfinite(position).all() or not np.isfinite(velocity).all():
        raise ValueError("Invalid parked articulation position or velocity")
    target = np.array([0., 0., -1000. - 10. * model])
    offset = position - target
    speed = float(np.linalg.norm(velocity))
    if np.any(np.abs(offset) > POSITION_TOLERANCE_M):
        raise ValueError("Inactive articulation is not parked at its target")
    if speed > LINEAR_SPEED_TOLERANCE_M_S:
        raise ValueError("Inactive articulation has nonzero linear speed")
    return dict(target_pos=target.tolist(), offset=offset.tolist(),
                linear_velocity=velocity.tolist(), linear_speed=speed,
                position_tolerance_m=POSITION_TOLERANCE_M,
                linear_speed_tolerance_m_s=LINEAR_SPEED_TOLERANCE_M_S)
