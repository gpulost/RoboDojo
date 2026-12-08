"""Keep a reused native articulation's first initial joints across rebinds."""

from copy import deepcopy


def _copy_initial(initial):
    if hasattr(initial, 'detach') and hasattr(initial, 'clone'):
        return initial.detach().clone()
    if hasattr(initial, 'copy'):
        return initial.copy()
    return deepcopy(initial)


def initialize_preserving_initial_joints(obj):
    """Reinitialize the view without recapturing an earlier episode's joints."""
    initial = getattr(obj, 'initial_joint_positions', None)
    if initial is None:
        obj.initialize()
        initial = getattr(obj, 'initial_joint_positions', None)
        if initial is not None:
            obj.initial_joint_positions = _copy_initial(initial)
        return
    saved = _copy_initial(initial)
    try:
        obj.initialize()
    finally:
        obj.initial_joint_positions = saved
