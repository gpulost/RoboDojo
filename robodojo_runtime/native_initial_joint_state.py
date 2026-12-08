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
    # Reused actors must restore their original joint velocity and drive state as
    # well as position. ArticulationObject.initialize captures drives once.
    obj._restore_initial_joint_dynamics = True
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


def reuses_articulations(scene):
    """Whether native benchmark scene binding retains articulation wrappers."""
    return any(getattr(scene, name, False) for name in (
        "_native_benchmark_articulation_rebind", "_native_benchmark_button_rebind",
        "_native_benchmark_swap_button_rebind", "_native_benchmark_laptop_rebind",
        "_native_benchmark_toaster_rebind", "_native_benchmark_toaster_pool",
        "_native_benchmark_laptop_pool"))
