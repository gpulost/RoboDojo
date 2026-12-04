"""Saved USD orientations and sign-invariant orientation comparison."""
import numpy as np


# USD/Isaac can reconstruct a quaternion vector component from a rounded float32
# scalar. Near identity, that amplification is larger than one float32 ULP.
# 1e-4 radians is approximately 0.0057 degrees.
ROTATION_TOLERANCE_RAD = 1e-4


def write_saved_orientation(prim, orientation):
    """Set the canonical USD orient op without Kit rounding the scalar to float32."""
    from pxr import Gf, Sdf

    attr = prim.GetAttribute("xformOp:orient")
    if not attr:
        raise ValueError(f"Missing canonical orient op on {prim.GetPath()}")
    quat = Gf.Quatd(*map(float, orientation))
    length = quat.GetLength()
    if not np.isfinite(length) or length <= 1e-12:
        raise ValueError(f"Invalid saved orientation on {prim.GetPath()}")
    # Isaac creates a double op by default but preserves an asset's existing float op.
    # Keep its name and order so native transform readers and subsequent writes agree.
    if attr.GetTypeName() != Sdf.ValueTypeNames.Quatd:
        attr.SetMetadata("typeName", str(Sdf.ValueTypeNames.Quatd))
    attr.Set(quat.GetNormalized())


def rotation_error_radians(actual, expected):
    a = np.asarray(actual, dtype=np.float64)
    b = np.asarray(expected, dtype=np.float64)
    if a.shape != (4,) or b.shape != (4,) or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Orientation must contain four finite quaternion components")
    norm_a, norm_b = np.linalg.norm(a), np.linalg.norm(b)
    if norm_a <= 1e-12 or norm_b <= 1e-12:
        raise ValueError("Orientation quaternion cannot have zero norm")
    a, b = a / norm_a, b / norm_b
    chord = min(np.linalg.norm(a - b), np.linalg.norm(a + b))
    return float(4 * np.arcsin(min(1., chord / 2)))
