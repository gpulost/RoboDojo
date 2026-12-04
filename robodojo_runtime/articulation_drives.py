"""Read and restore the persistent control channels of a singleton PhysX articulation."""
import torch


def read_drives(view):
    return {field: getattr(view, f"get_dof_{field}")().clone()
            for field in ("position_targets", "velocity_targets", "actuation_forces")}


def restore_drives(view, state):
    indices = torch.tensor([0], dtype=torch.int32, device=state["position_targets"].device)
    for field, target in state.items():
        getattr(view, f"set_dof_{field}")(target, indices)
