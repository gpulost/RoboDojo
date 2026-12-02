"""Scheduling helper for the opt-in candidate observation experiment."""


def candidate_observation_due(step, total_steps, stride):
    """Keep first and last 5-step capture; subsample other capture points."""
    if stride < 1:
        raise ValueError("candidate observation stride must be positive")
    if step % 5:
        return False
    return (step // 5) % stride == 0 or step + 5 >= total_steps
