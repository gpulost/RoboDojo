"""Identity-bound conversion of native cloth snapshots for a target lane.

This provisional conversion assumes point coordinates and velocities use
USD's mesh-local frame; positions are stored relative to the environment origin
so the snapshot is lane independent. PhysX tests must verify the velocity frame
and solver state; USD readback alone does not establish either.
"""
from __future__ import annotations

from collections import OrderedDict
from copy import deepcopy
from functools import lru_cache
import hashlib
import json
from pathlib import Path

import numpy as np


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def assets_fingerprint(root, manifest_path, manifest_sha256, selected_paths):
    """Verify the sealed manifest and every explicitly selected USD asset."""
    root = Path(root)
    if not root.is_absolute() or not root.is_dir():
        raise ValueError("Cloth asset root must be an existing absolute directory")
    manifest_path = Path(manifest_path)
    if not manifest_path.is_absolute() or file_sha256(manifest_path) != manifest_sha256:
        raise ValueError("Cloth asset manifest SHA256 differs")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict):
        raise ValueError("Cloth asset manifest is invalid")
    selected = {}
    for path in selected_paths:
        path = Path(path)
        if not path.is_absolute() or not path.is_relative_to(root) or ".." in path.parts:
            raise ValueError("Selected cloth-scene asset escapes the configured root")
        relative = path.relative_to(root).as_posix()
        actual = file_sha256(path)
        if manifest.get(relative) != actual:
            raise ValueError(f"Cloth-scene asset differs from manifest: {relative}")
        selected[relative] = actual
    if not selected:
        raise ValueError("Cloth-scene asset inventory is empty")
    data = json.dumps({"manifest": manifest_sha256, "selected": selected},
                      sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(data).hexdigest()


@lru_cache(maxsize=1)
def runtime_fingerprint():
    """Bind snapshots to the loaded runtime Python source tree."""
    root = Path(__file__).resolve().parent
    rows = [(p.relative_to(root).as_posix(), file_sha256(p))
            for p in sorted(root.rglob("*.py")) if "__pycache__" not in p.parts]
    if not rows:
        raise ValueError("Runtime Python source tree is empty")
    return hashlib.sha256(json.dumps(rows, separators=(",", ":")).encode("utf-8")).hexdigest()


def native_candidate_config(config):
    """Use the actual native path, preserving asset and non-shared physics settings."""
    if config.get("task_name") not in ("fold_clothes", "fold_clothes_random"):
        raise ValueError("Native settled-cloth candidates require a fold task")
    candidate = {key: deepcopy(value) for key, value in config.items() if not key.startswith("shared_world")}
    candidate["shared_world"] = False
    candidate["random"] = False  # layout and simulation seed are supplied explicitly
    return candidate


def identity(task, layout, seed, asset_sha256, config):
    if task not in ("fold_clothes", "fold_clothes_random"):
        raise ValueError("Settled cloth snapshot is limited to the fold tasks")
    if type(seed) is not int or seed < 0:
        raise ValueError("Settled cloth seed must be a nonnegative integer")
    if not isinstance(asset_sha256, str) or len(asset_sha256) != 64 or any(c not in "0123456789abcdef" for c in asset_sha256):
        raise ValueError("A lowercase SHA256 for the cloth asset is required")
    payload = {"task": task, "layout": layout, "seed": seed,
               "asset_sha256": asset_sha256, "config": config}
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _inputs(points, velocities, frame, origin):
    points = np.asarray(points, dtype=np.float64)
    velocities = np.asarray(velocities, dtype=np.float64)
    frame = np.asarray(frame, dtype=np.float64)
    origin = np.asarray(origin, dtype=np.float64)
    if (points.ndim != 2 or points.shape[1:] != (3,) or len(points) == 0 or
            velocities.shape != points.shape or frame.shape != (4, 4) or origin.shape != (3,) or
            not all(np.isfinite(x).all() for x in (points, velocities, frame, origin))):
        raise ValueError("Cloth snapshot points, velocities, frame, or lane origin are invalid")
    if not np.allclose(frame[:3, 3], 0, atol=1e-10, rtol=0) or not np.isclose(frame[3, 3], 1, atol=1e-10, rtol=0):
        raise ValueError("Cloth frame must be affine in USD row-vector convention")
    if abs(np.linalg.det(frame[:3, :3])) < 1e-10:
        raise ValueError("Cloth frame is singular")
    return points, velocities, frame, origin


def validate_lane_pose(pos, ori):
    pos = np.asarray(pos, dtype=np.float64)
    ori = np.asarray(ori, dtype=np.float64)
    if pos.shape != (3,) or ori.shape != (4,) or not np.isfinite(pos).all() or not np.isfinite(ori).all():
        raise ValueError("Cloth snapshot lane pose must be finite 3D position and 4D quaternion")
    norm = float(np.linalg.norm(ori))
    if not np.isfinite(norm) or norm < 1e-6:
        raise ValueError("Cloth snapshot lane orientation quaternion is degenerate")
    return pos.astype(np.float32), (ori / norm).astype(np.float32)


def to_lane_state(points, velocities, frame, origin):
    points, velocities, frame, origin = _inputs(points, velocities, frame, origin)
    return {"positions": points @ frame[:3, :3] + frame[3, :3] - origin,
            "velocities": velocities @ frame[:3, :3]}


def to_mesh_state(snapshot, frame, origin):
    points, velocities, frame, origin = _inputs(snapshot["positions"], snapshot["velocities"], frame, origin)
    inverse = np.linalg.inv(frame[:3, :3])
    return {"positions": ((points + origin - frame[3, :3]) @ inverse).astype(np.float32),
            "velocities": (velocities @ inverse).astype(np.float32)}


def compute_smooth_normals(points, face_vertex_counts, face_vertex_indices,
                           interpolation="vertex", orientation="rightHanded"):
    """Compute area-weighted smooth mesh normals matching USD interpolation."""
    pts = np.asarray(points, dtype=np.float64)
    counts = np.asarray(face_vertex_counts, dtype=np.int64)
    indices = np.asarray(face_vertex_indices, dtype=np.int64)
    if pts.ndim != 2 or pts.shape[1:] != (3,) or len(pts) == 0 or not np.isfinite(pts).all():
        raise ValueError("Mesh points must be a non-empty finite (N, 3) array")
    if counts.ndim != 1 or len(counts) == 0 or np.any(counts < 3):
        raise ValueError("Mesh faceVertexCounts must be a non-empty 1D array with counts >= 3")
    if indices.ndim != 1 or len(indices) != int(counts.sum()):
        raise ValueError("Mesh faceVertexIndices length does not match faceVertexCounts")
    if np.any(indices < 0) or np.any(indices >= len(pts)):
        raise ValueError("Mesh faceVertexIndices contains out-of-range vertex index")
    if orientation not in ("rightHanded", "leftHanded"):
        raise ValueError(f"Unsupported USD mesh orientation: {orientation}")

    sign = -1.0 if orientation == "leftHanded" else 1.0
    vertex_normals = np.zeros((len(pts), 3), dtype=np.float64)
    if np.all(counts == 3):
        tris = indices.reshape(-1, 3)
        face_normals = np.cross(pts[tris[:, 1]] - pts[tris[:, 0]], pts[tris[:, 2]] - pts[tris[:, 0]]) * sign
        np.add.at(vertex_normals, tris[:, 0], face_normals)
        np.add.at(vertex_normals, tris[:, 1], face_normals)
        np.add.at(vertex_normals, tris[:, 2], face_normals)
    else:
        face_normals = np.zeros((len(counts), 3), dtype=np.float64)
        offset = 0
        for face_idx, count in enumerate(counts):
            c = int(count)
            face = indices[offset:offset + c]
            offset += c
            p0 = pts[face[0]]
            fn = np.cross(pts[face[1:-1]] - p0, pts[face[2:]] - p0).sum(axis=0) * sign
            face_normals[face_idx] = fn
            vertex_normals[face] += fn

    def _normalize(vectors):
        lengths = np.linalg.norm(vectors, axis=1, keepdims=True)
        fallback = np.zeros_like(vectors)
        fallback[:, 2] = 1.0
        return np.where(lengths > 1e-12, vectors / np.maximum(lengths, 1e-12), fallback).astype(np.float32)

    if interpolation == "faceVarying":
        return _normalize(vertex_normals)[indices]
    if interpolation in ("vertex", "varying"):
        return _normalize(vertex_normals)
    if interpolation == "uniform":
        return _normalize(face_normals)
    if interpolation == "constant":
        return _normalize(face_normals.sum(axis=0, keepdims=True))
    raise ValueError(f"Unsupported USD normals interpolation: {interpolation}")


class SnapshotCache:
    """Bounded per-World cache; return copies so callers cannot mutate entries."""
    def __init__(self, limit=16):
        if type(limit) is not int or not 1 <= limit <= 128:
            raise ValueError("Settled cloth cache limit must be 1..128")
        self.limit = limit
        self._items = OrderedDict()

    def get(self, key):
        if key not in self._items:
            return None
        self._items.move_to_end(key)
        return deepcopy(self._items[key])

    def put(self, key, value):
        if not isinstance(key, str) or len(key) != 64:
            raise ValueError("Settled cloth cache key must be a SHA256")
        self._items[key] = deepcopy(value)
        self._items.move_to_end(key)
        if len(self._items) > self.limit:
            self._items.popitem(last=False)
