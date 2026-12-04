import numpy as np
import pytest

from robodojo_runtime.rotations import ROTATION_TOLERANCE_RAD, rotation_error_radians, write_saved_orientation


def test_near_identity_gpu_float_reconstruction_and_sign():
    expected = np.array([0.99999872, 0., 0., -0.001599998])
    actual = np.array([0.99999875, 0., 0., -0.001582212], dtype=np.float32)
    assert rotation_error_radians(actual, expected) < ROTATION_TOLERANCE_RAD
    assert rotation_error_radians(-actual, expected) < ROTATION_TOLERANCE_RAD
    assert rotation_error_radians([1., 0., 0., 0.], expected) > ROTATION_TOLERANCE_RAD


@pytest.mark.parametrize("bad", ([0., 0., 0., 0.], [np.nan, 0., 0., 0.], [1., 0., 0.]))
def test_rejects_invalid_orientation(bad):
    with pytest.raises(ValueError):
        rotation_error_radians(bad, [1., 0., 0., 0.])


@pytest.mark.parametrize("precision", ["Float", "Double"])
def test_saved_orientation_restores_actual_usd_transform_near_identity(precision):
    pytest.importorskip("pxr.UsdGeom")
    from pxr import Gf, Usd, UsdGeom

    # Pinned insert_key layout 36, captured after Kit sent this orientation through float32.
    saved = np.array([0.999999959193081, 0., 0., 0.00028568135445095907])
    source = Usd.Stage.CreateInMemory()
    authored = UsdGeom.Xform.Define(source, "/Asset")
    source.SetDefaultPrim(authored.GetPrim())
    authored.AddTranslateOp().Set(Gf.Vec3d(1, 2, 3))
    op = authored.AddOrientOp(getattr(UsdGeom.XformOp, "Precision" + precision))
    quat_type = Gf.Quatf if precision == "Float" else Gf.Quatd
    op.Set(quat_type(*saved.astype(np.float32).tolist()))
    authored.AddScaleOp().Set(Gf.Vec3f(1, 2, 3))
    stage = Usd.Stage.CreateInMemory()
    selected, peer = [UsdGeom.Xform.Define(stage, path) for path in ("/Selected", "/Peer")]
    for xform in (selected, peer):
        xform.GetPrim().GetReferences().AddReference(source.GetRootLayer().identifier)

    def read_orientation(xform):
        quat = xform.GetLocalTransformation().RemoveScaleShear().ExtractRotationQuat()
        return [quat.GetReal(), *quat.GetImaginary()]

    before = peer.GetLocalTransformation()
    order = selected.GetXformOpOrderAttr().Get()
    assert rotation_error_radians(read_orientation(selected), saved) > ROTATION_TOLERANCE_RAD
    for orientation in (-saved, saved):
        write_saved_orientation(selected.GetPrim(), orientation)
        assert rotation_error_radians(read_orientation(selected), saved) < 1e-10
    assert selected.GetXformOpOrderAttr().Get() == order
    assert selected.GetLocalTransformation().ExtractTranslation() == Gf.Vec3d(1, 2, 3)
    assert selected.GetOrderedXformOps()[-1].Get() == Gf.Vec3f(1, 2, 3)
    assert peer.GetLocalTransformation() == before
    assert authored.GetLocalTransformation() == before
    assert op.GetPrecision() == getattr(UsdGeom.XformOp, "Precision" + precision)
