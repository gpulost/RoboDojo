"""Keep a reused native articulation's first initial joints across rebinds."""

from copy import deepcopy


def initialize_preserving_initial_joints(obj):
    """Reinitialize the view without recapturing an earlier episode's joints."""
    initial = getattr(obj, 'initial_joint_positions', None)
    if initial is None:
        obj.initialize()
        return
    if hasattr(initial, 'detach') and hasattr(initial, 'clone'):
        saved = initial.detach().clone()
    elif hasattr(initial, 'copy'):
        saved = initial.copy()
    else:
        saved = deepcopy(initial)
    try:
        obj.initialize()
    finally:
        obj.initial_joint_positions = saved
