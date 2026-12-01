"""Narrow detection and bounded retry for transient camera readiness."""

import time


_FULL_APERTURE = (0.0, 0.0, 1.0, 1.0)


class CandidateCameraTimeout(RuntimeError):
    """Candidate-only camera readiness budget was exhausted."""


def restore_missing_full_aperture(settings, windows, *, target_present):
    """Repair absent RTX coordinates only after validating all USD render windows.

    Never rewrite partially configured coordinates or an authored non-default
    window. `windows` includes every stage RenderProduct and RenderSettings.
    """
    values = [settings.get(f"/rtx/dataWindowNDC/{i}") for i in range(4)]
    if all(value is not None for value in values):
        return False
    if any(value is not None for value in values):
        raise RuntimeError(f"Partial RTX dataWindowNDC is unsafe to repair: {values}")
    if not target_present or not windows or any(tuple(window) != _FULL_APERTURE for window in windows):
        raise RuntimeError("Missing RTX dataWindowNDC with unknown or non-default USD render window")
    settings.set('/rtx/dataWindowNDC', list(_FULL_APERTURE))
    actual = [settings.get(f"/rtx/dataWindowNDC/{i}") for i in range(4)]
    if tuple(actual) != _FULL_APERTURE:
        raise RuntimeError(f"Failed to restore RTX dataWindowNDC: {actual}")
    return True


def _repair_missing_window(product_path):
    if not product_path:
        return False
    import carb
    import omni.usd
    from pxr import UsdRender

    settings = carb.settings.get_settings()
    values = [settings.get(f"/rtx/dataWindowNDC/{i}") for i in range(4)]
    if all(value is not None for value in values):
        return False
    stage = omni.usd.get_context().get_stage()
    if stage is None:
        raise RuntimeError("Missing USD stage while recovering RTX dataWindowNDC")
    windows, products = [], set()
    for prim in stage.Traverse():
        if prim.IsA(UsdRender.Product):
            obj = UsdRender.Product(prim)
            products.add(str(prim.GetPath()))
        elif prim.IsA(UsdRender.Settings):
            obj = UsdRender.Settings(prim)
        else:
            continue
        value = obj.GetDataWindowNDCAttr().Get()
        if value is None:
            raise RuntimeError(f"USD render window missing on {prim.GetPath()}")
        windows.append(value)
    return restore_missing_full_aperture(settings, windows, target_present=str(product_path) in products)


def read_replicator_annotator(read, *, device, camera, annotator, not_ready, product_path=None):
    """Translate only Replicator's known missing overscan metadata failure."""
    try:
        return read(device=device)
    except IndexError as error:
        # Replicator resizes before its own empty-buffer/cache check. Only a
        # genuine empty 1-D buffer for a 2-D annotator is transient here.
        caller = None
        frame = error.__traceback__
        while frame is not None and frame.tb_next is not None:
            caller, frame = frame, frame.tb_next
        code = frame.tb_frame.f_code if frame is not None else None
        path = code.co_filename.replace("\\", "/") if code else ""
        local = frame.tb_frame.f_locals if frame else {}
        data, params = local.get("data"), local.get("data_params")
        parent = caller.tb_frame if caller else None
        owner = parent.f_locals.get("cls") if parent else None
        annotator_id = parent.f_locals.get("annotator_id") if parent else None
        if (str(error) == "tuple index out of range"
                and code is not None and code.co_name == "_resize_data_for_overscan"
                and path.endswith("/omni/replicator/core/scripts/utils/annotator_utils.py")
                and getattr(data, "shape", None) == (0,)
                and getattr(data, "size", None) == 0
                and isinstance(params, dict) and params.get("is2DArray") is True
                and parent is not None and parent.f_code.co_name == "get_data"
                and owner is not None and getattr(owner, "__name__", None) == "AnnotatorCache"
                and annotator_id is not None):
            # The vendor would clear this cache after handling an empty array,
            # but its resize raised before reaching that branch.
            owner.clear(annotator_id)
            raise not_ready(f"Camera {camera}: annotator {annotator} returned an empty 2D buffer") from error
        raise
    except TypeError as error:
        frame = error.__traceback__
        while frame is not None and frame.tb_next is not None:
            frame = frame.tb_next
        code = frame.tb_frame.f_code if frame is not None else None
        path = code.co_filename.replace('\\', '/') if code else ''
        if (str(error) == "unsupported operand type(s) for -: 'NoneType' and 'NoneType'"
                and code is not None and code.co_name == '_resize_data_for_overscan'
                and '/omni/replicator/core/scripts/utils/annotator_utils.py' in path):
            restored = _repair_missing_window(product_path)
            detail = "restored verified full-aperture RTX window" if restored else "overscan metadata is not ready"
            raise not_ready(f"Camera {camera}: annotator {annotator} {detail}") from error
        raise


def retry_candidate_observation(read, render, not_ready, *, attempts=20, timeout_s=30):
    """Retry only an explicitly unready observation without stepping physics."""
    deadline = time.monotonic() + timeout_s
    for attempt in range(attempts):
        try:
            return read()
        except not_ready as error:
            if attempt + 1 == attempts or time.monotonic() >= deadline:
                raise CandidateCameraTimeout(f"Candidate camera was not ready after {attempt + 1} attempts: {error}") from error
            render()
