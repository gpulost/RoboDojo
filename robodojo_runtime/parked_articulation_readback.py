"""Check that a live inactive articulation remains near its parking point."""

import numpy as np


# Metres and metres/second. These are bounded diagnostic tolerances, not a
# claim that an additional parked actor is physically equivalent to no actor.
POSITION_TOLERANCE_M = 0.05
LINEAR_SPEED_TOLERANCE_M_S = 0.01


def _numpy(value):
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value, dtype=float).reshape(-1)


def parked_readback(obj, model, world_position, tick, write_tick):
    velocity = obj.get_linear_velocity()
    velocity = _numpy(velocity)
    position = _numpy(world_position)
    origin = _numpy(obj.env_origin)
    if (position.shape != (3,) or velocity.shape != (3,) or origin.shape != (3,)
            or not np.isfinite(position).all() or not np.isfinite(velocity).all() or not np.isfinite(origin).all()
            or type(tick) is not int or type(write_tick) is not int or tick < write_tick):
        raise ValueError("Invalid parked articulation position or velocity")
    target = np.array([0., 0., -1000. - 10. * model]) + origin
    offset = position - target
    speed = float(np.linalg.norm(velocity))
    if np.any(np.abs(offset) > POSITION_TOLERANCE_M):
        raise ValueError("Inactive articulation is not parked at its target")
    if speed > LINEAR_SPEED_TOLERANCE_M_S:
        raise ValueError("Inactive articulation has nonzero linear speed")
    return dict(world_pos=position.tolist(), env_origin=origin.tolist(), target_pos=target.tolist(), offset=offset.tolist(),
                linear_velocity=velocity.tolist(), linear_speed=speed,
                position_tolerance_m=POSITION_TOLERANCE_M,
                linear_speed_tolerance_m_s=LINEAR_SPEED_TOLERANCE_M_S,
                physics_tick=tick, park_write_tick=write_tick, physics_ticks_since_park=tick-write_tick,
                readback_scope="post_write_echo_backend_unverified")
