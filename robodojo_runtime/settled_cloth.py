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
import os
from pathlib import Path
import secrets

import numpy as np


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def assets_fingerprint_direct(root, selected_paths):
    """Hash every explicitly selected asset under root when no external manifest is pinned."""
    root = Path(root)
    if not root.is_absolute() or not root.is_dir():
        raise ValueError("Cloth asset root must be an existing absolute directory")
    selected = {}
    for path in selected_paths:
        path = Path(path)
        if not path.is_absolute() or not path.is_relative_to(root) or ".." in path.parts:
            raise ValueError("Selected cloth-scene asset escapes the configured root")
        relative = path.relative_to(root).as_posix()
        selected[relative] = file_sha256(path)
    if not selected:
        raise ValueError("Cloth-scene asset inventory is empty")
    data = json.dumps({"manifest": None, "selected": selected},
                      sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(data).hexdigest()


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


_NON_PHYSICS_CONFIG_KEYS = frozenset({
    "save_dir",
    "cuda_device",
    "eval_seed",
    "layout_rng_seed",
    "layout_rng_lane_offset",
    "headless",
    "max_episode_steps",
})


def native_candidate_config(config):
    """Use the actual native path, preserving asset and non-shared physics settings."""
    if config.get("task_name") not in ("fold_clothes", "fold_clothes_random"):
        raise ValueError("Native settled-cloth candidates require a fold task")
    candidate = {key: deepcopy(value) for key, value in config.items() if not key.startswith("shared_world")}
    candidate["shared_world"] = False
    candidate["random"] = False  # layout and simulation seed are supplied explicitly
    return candidate


def snapshot_config_identity(config):
    """Return the physics- and scene-relevant native config subset for snapshot caching."""
    candidate = native_candidate_config(config)
    for key in _NON_PHYSICS_CONFIG_KEYS:
        candidate.pop(key, None)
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


_SNAPSHOT_DISK_SCHEMA = "robodojo-settled-cloth-snapshot-v1"


def _encode_body_key(value):
    if isinstance(value, tuple):
        return {"__tuple__": [_encode_body_key(item) for item in value]}
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise ValueError(f"Unsupported rigid body key element in settled snapshot: {type(value).__name__}")


def _decode_body_key(value):
    if isinstance(value, dict) and list(value.keys()) == ["__tuple__"]:
        return tuple(_decode_body_key(item) for item in value["__tuple__"])
    return value


def _write_candidate_disk(cache_dir: Path, key: str, candidate):
    if not isinstance(candidate, tuple) or len(candidate) != 4 or candidate[3] != key:
        raise ValueError("Disk-backed settled cloth cache requires a verified 4-tuple candidate")
    state, instruction, cloth_snapshot, _ = candidate
    if not isinstance(state, tuple) or len(state) != 3 or not isinstance(instruction, str) or not isinstance(cloth_snapshot, dict):
        raise ValueError("Settled cloth candidate payload structure is invalid")
    bodies, robots, cameras = state
    arrays = {
        "cloth_positions": np.asarray(cloth_snapshot["positions"]),
        "cloth_velocities": np.asarray(cloth_snapshot["velocities"]),
    }
    body_keys = []
    body_part_counts = []
    for index, (body_key, parts) in enumerate(sorted(bodies.items(), key=lambda item: repr(item[0]))):
        body_keys.append(_encode_body_key(body_key))
        body_part_counts.append(len(parts))
        for part_idx, arr in enumerate(parts):
            arrays[f"body_{index}_{part_idx}"] = np.asarray(arr)
    robot_part_counts = []
    for index, parts in enumerate(robots):
        robot_part_counts.append(len(parts))
        for part_idx, arr in enumerate(parts):
            arrays[f"robot_{index}_{part_idx}"] = np.asarray(arr)
    camera_part_counts = []
    for index, parts in enumerate(cameras):
        camera_part_counts.append(len(parts))
        for part_idx, arr in enumerate(parts):
            arrays[f"camera_{index}_{part_idx}"] = np.asarray(arr)

    cloth_meta = {k: v for k, v in cloth_snapshot.items() if k not in ("positions", "velocities")}
    bucket = cache_dir / key[:2]
    bucket.mkdir(parents=True, exist_ok=True)
    nonce = f"{os.getpid()}.{secrets.token_hex(6)}"
    npz_tmp = bucket / f".{key}.{nonce}.npz.tmp"
    json_tmp = bucket / f".{key}.{nonce}.json.tmp"
    npz_final = bucket / f"{key}.npz"
    json_final = bucket / f"{key}.json"
    try:
        with npz_tmp.open("wb") as stream:
            np.savez_compressed(stream, **arrays)
        npz_sha = file_sha256(npz_tmp)
        meta = {
            "schema": _SNAPSHOT_DISK_SCHEMA,
            "key": key,
            "npz_sha256": npz_sha,
            "instruction": instruction,
            "body_keys": body_keys,
            "body_part_counts": body_part_counts,
            "robot_part_counts": robot_part_counts,
            "camera_part_counts": camera_part_counts,
            "cloth_meta": cloth_meta,
        }
        json_tmp.write_text(json.dumps(meta, sort_keys=True, allow_nan=False), encoding="utf-8")
        os.replace(npz_tmp, npz_final)
        os.replace(json_tmp, json_final)
    except Exception:
        for tmp in (npz_tmp, json_tmp):
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass
        raise


def _read_candidate_disk(cache_dir: Path, key: str):
    bucket = cache_dir / key[:2]
    json_path = bucket / f"{key}.json"
    npz_path = bucket / f"{key}.npz"
    if not json_path.is_file() or not npz_path.is_file():
        return None
    try:
        meta = json.loads(json_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ValueError(f"Corrupted settled cloth metadata for {key}") from exc
    if not isinstance(meta, dict) or meta.get("schema") != _SNAPSHOT_DISK_SCHEMA or meta.get("key") != key:
        raise ValueError(f"Settled cloth snapshot metadata schema or key mismatch for {key}")
    if file_sha256(npz_path) != meta.get("npz_sha256"):
        raise ValueError(f"Settled cloth snapshot NPZ SHA256 mismatch for {key}")
    with np.load(npz_path, allow_pickle=False) as data:
        bodies = {}
        for index, (encoded_key, part_count) in enumerate(
            zip(meta["body_keys"], meta["body_part_counts"], strict=True)
        ):
            bodies[_decode_body_key(encoded_key)] = tuple(
                np.array(data[f"body_{index}_{p}"], copy=True) for p in range(part_count)
            )
        robots = [
            tuple(np.array(data[f"robot_{index}_{p}"], copy=True) for p in range(part_count))
            for index, part_count in enumerate(meta["robot_part_counts"])
        ]
        cameras = [
            tuple(np.array(data[f"camera_{index}_{p}"], copy=True) for p in range(part_count))
            for index, part_count in enumerate(meta["camera_part_counts"])
        ]
        cloth_snapshot = deepcopy(meta["cloth_meta"])
        cloth_snapshot["positions"] = np.array(data["cloth_positions"], copy=True)
        cloth_snapshot["velocities"] = np.array(data["cloth_velocities"], copy=True)
    return (bodies, robots, cameras), meta["instruction"], cloth_snapshot, key


class SnapshotCache:
    """Bounded per-World cache with optional persistent SHA256-verified disk backing."""
    def __init__(self, limit=16, cache_dir=None):
        if type(limit) is not int or not 1 <= limit <= 128:
            raise ValueError("Settled cloth cache limit must be 1..128")
        if cache_dir is not None:
            if not isinstance(cache_dir, (str, Path)) or not str(cache_dir):
                raise ValueError("Settled cloth cache_dir must be a non-empty absolute path")
            path = Path(cache_dir)
            if not path.is_absolute() or ".." in path.parts:
                raise ValueError("Settled cloth cache_dir must be an absolute path without '..'")
            cache_dir = path
        self.limit = limit
        self.cache_dir = cache_dir
        self._items = OrderedDict()
        self.stats = {"hits_memory": 0, "hits_disk": 0, "misses": 0, "writes_disk": 0}

    def get(self, key):
        if key in self._items:
            self._items.move_to_end(key)
            self.stats["hits_memory"] += 1
            return deepcopy(self._items[key])
        if self.cache_dir is not None and isinstance(key, str) and len(key) == 64:
            loaded = _read_candidate_disk(self.cache_dir, key)
            if loaded is not None:
                self._items[key] = deepcopy(loaded)
                self._items.move_to_end(key)
                if len(self._items) > self.limit:
                    self._items.popitem(last=False)
                self.stats["hits_disk"] += 1
                return deepcopy(loaded)
        self.stats["misses"] += 1
        return None

    def put(self, key, value):
        if not isinstance(key, str) or len(key) != 64:
            raise ValueError("Settled cloth cache key must be a SHA256")
        if self.cache_dir is not None:
            _write_candidate_disk(self.cache_dir, key, value)
            self.stats["writes_disk"] += 1
        self._items[key] = deepcopy(value)
        self._items.move_to_end(key)
        if len(self._items) > self.limit:
            self._items.popitem(last=False)
