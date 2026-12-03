"""Manage render products and annotators for camera observations."""

from collections.abc import Sequence
from copy import deepcopy

import numpy as np
from omegaconf import DictConfig, OmegaConf
import torch
import warp as wp

from env.camera_manager.camera_manager import CameraManager
from env.camera_manager.capture.camera_view import ANNOTATOR_SPEC, CameraView
from env.environment.isaac.isaac_rl_env import IsaacRLEnv


class TiledCaptureManager:
    """Capture camera batches or use a separate product for each camera prim."""

    def __init__(
        self,
        num_envs: int,
        config: DictConfig,
        camera_manager: CameraManager,
        device: torch.device,
        *,
        per_camera_render_products: bool = False,
    ):
        self.sim: IsaacRLEnv | None = None
        self.config = config
        self.camera_manager = camera_manager
        self.num_envs = num_envs
        self.device = device
        self.per_camera_render_products = per_camera_render_products
        self.cameras = camera_manager.cameras
        self.camera_names = camera_manager.camera_names
        self.num_cams = 0
        self.annotator_type: list[list[str]] = []
        self.camera_prim_paths: list[list[str]] = []
        self._camera_views: list[list[CameraView]] = []
        self._output_buffers: dict[str, dict[str, wp.array]] = {}
        self._initialized_cameras = None

    @property
    def tiled_cameras(self):
        return [view for views in self._camera_views for view in views]

    @property
    def tiled_render_products(self):
        return [view._render_product for view in self.tiled_cameras]

    def initialize(self, sim: IsaacRLEnv):
        self.cameras = self.camera_manager.cameras
        self.camera_names = self.camera_manager.camera_names
        self.num_cams = len(self.cameras[0])
        self.sim = sim

    def init_cameras(self):
        cameras = self.camera_manager.cameras
        if self._initialized_cameras is cameras:
            return
        self._destroy_products()
        self.cameras = cameras
        self.camera_names = self.camera_manager.camera_names
        self.num_cams = len(cameras[0])
        self.camera_prim_paths = [[camera.prim_path for camera in row] for row in cameras]

        config = self.config.get("annotator")
        annotator_config = OmegaConf.to_container(config, resolve=True) if config is not None else {}
        try:
            for cam_id, camera_name in enumerate(self.camera_names[0]):
                capture_config = annotator_config.get(camera_name, annotator_config.get("common")) or {}
                annotators = [
                    setting["type"] for name, setting in capture_config.items() if name != "enabled"
                ] if capture_config.get("enabled", False) else []
                self.annotator_type.append(annotators)
                views = []
                self._camera_views.append(views)
                if not annotator_config:
                    continue

                paths = [row[cam_id] for row in self.camera_prim_paths]
                if self.per_camera_render_products:
                    # One tile per product keeps each camera at its native resolution.
                    for env_id, path in enumerate(paths):
                        self._add_view(
                            views, [path], cameras[env_id][cam_id]._resolution, annotators,
                            name=f"camera_{cam_id}_{env_id}",
                        )
                else:
                    self._add_view(views, paths, cameras[0][cam_id]._resolution, annotators)
        except BaseException as error:
            try:
                self._destroy_products()
            except Exception as cleanup_error:
                error.add_note(f"Capture setup cleanup failed: {cleanup_error!r}")
            raise
        self._initialized_cameras = cameras

    def _add_view(self, views, paths, resolution, annotators, **kwargs):
        view = CameraView(paths, camera_resolution=list(resolution), output_annotators=annotators, **kwargs)
        views.append(view)

        width, height = resolution
        self._output_buffers[view._render_product_path] = {
            kind: wp.zeros(
                (len(paths), height, width, ANNOTATOR_SPEC[kind]["channels"]),
                dtype=ANNOTATOR_SPEC[kind]["dtype"],
                device="cuda:0",
            )
            for kind in annotators
        }

    def _read_view(self, view, annotator_name):
        out, info = view.get_data(
            annotator_name, out=self._output_buffers[view._render_product_path][annotator_name]
        )
        if annotator_name == "rgb" and hasattr(self, "rgb_read_counts"):
            self.rgb_read_counts[str(view._render_product_path)] += 1
        if isinstance(out, wp.array) and out.device.is_cuda:
            # Warp makes a host copy for CUDA arrays.
            return out.numpy(), deepcopy(info)
        if torch.is_tensor(out):
            out = out.detach().cpu().numpy()
        elif hasattr(out, "numpy"):
            out = out.numpy()
        return np.array(out, copy=True), deepcopy(info)

    def step(self, env_ids: Sequence[int] | None = None, cam_ids: Sequence[int] | None = None):
        """Return annotator data by selected camera, annotator and lane, in the caller's order."""
        env_ids = range(self.num_envs) if env_ids is None else tuple(env_ids)
        cam_ids = range(self.num_cams) if cam_ids is None else cam_ids

        data = []
        for cam_id in cam_ids:
            cam_data = {}
            views = self._camera_views[cam_id]
            for annotator_name in self.annotator_type[cam_id]:
                if self.per_camera_render_products:
                    env_list = []
                    for env_id in env_ids:
                        image, info = self._read_view(views[env_id], annotator_name)
                        env_list.append({"data": image[0], "info": info})
                elif env_ids:
                    images, info = self._read_view(views[0], annotator_name)
                    env_list = [{"data": images[env_id], "info": info} for env_id in env_ids]
                else:
                    env_list = []
                cam_data[annotator_name] = env_list
            data.append(cam_data)
        return data

    def reset(self):
        """Retain products for soft resets and rebuild when camera handles are replaced."""
        self.init_cameras()

    def _destroy_products(self):
        views = self.tiled_cameras
        self._camera_views.clear()
        self._output_buffers.clear()
        self.annotator_type.clear()
        self.camera_prim_paths.clear()
        self._initialized_cameras = None

        # Detach all annotators before destroying any Replicator graphs.
        errors = []
        for method in ("detach_annotators", "destroy_render_product"):
            for view in views:
                try:
                    getattr(view, method)()
                except Exception as error:
                    errors.append(error)
        if errors:
            raise ExceptionGroup("Could not release all camera products", errors)

    def destroy(self):
        try:
            self._destroy_products()
        finally:
            self.cameras = []
            self.camera_names = []
            self.sim = None
