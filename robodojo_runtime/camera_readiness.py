"""Narrow detection and bounded retry for transient camera readiness."""

import time


_FULL_APERTURE = (0.0, 0.0, 1.0, 1.0)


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
                raise RuntimeError(f"Candidate camera was not ready after {attempt + 1} attempts: {error}") from error
            render()
