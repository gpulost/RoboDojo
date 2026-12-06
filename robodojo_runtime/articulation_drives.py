"""Read and restore the persistent control channels of a singleton PhysX articulation."""
import torch


def read_drives(view):
    return {field: getattr(view, f"get_dof_{field}")().clone()
            for field in ("position_targets", "velocity_targets", "actuation_forces")}


def restore_drives(view, state):
    indices = torch.tensor([0], dtype=torch.int32, device=state["position_targets"].device)
    for field, target in state.items():
        getattr(view, f"set_dof_{field}")(target, indices)


def disable_articulation_sleep(stage):
    """Keep mixed-size articulations in the GPU solver's active set before first play."""
    from pxr import PhysxSchema, Usd, UsdPhysics
    attrs = {}
    for prim in Usd.PrimRange.Stage(stage, Usd.TraverseInstanceProxies()):
        if not prim.HasAPI(UsdPhysics.ArticulationRootAPI):
            continue
        api = PhysxSchema.PhysxArticulationAPI.Apply(prim)
        attr = api.CreateSleepThresholdAttr()
        previous = attr.Get()
        if not attr.Set(0.0) or attr.Get() != 0.0:
            raise RuntimeError(f"Cannot disable articulation sleeping at {prim.GetPath()}")
        attrs[attr] = previous
    if not attrs:
        raise RuntimeError("Shared World has no native articulation roots")
    return attrs
