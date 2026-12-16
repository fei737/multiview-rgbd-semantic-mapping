"""Apple Hypersim scene I/O, radial-to-Z depth conversion, and geometry alignment check."""

from pathlib import Path
import cv2
import h5py
import numpy as np
import pandas as pd
import torch


def get_hypersim_intrinsics(width: int = 1024, height: int = 768, fov_x_deg: float = 60.0) -> torch.Tensor:
    """Return standard 3x3 pinhole intrinsic matrix K for Hypersim (60-deg horizontal FOV)."""
    fov_x_rad = np.deg2rad(fov_x_deg)
    fx = float(width / (2.0 * np.tan(fov_x_rad / 2.0)))
    fy = fx
    cx = (width - 1.0) / 2.0
    cy = (height - 1.0) / 2.0
    return torch.tensor(
        [[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=torch.float32
    )


def radial_to_z_depth(depth_radial: np.ndarray, K: torch.Tensor) -> np.ndarray:
    """Convert Hypersim Euclidean ray distance from optical center to optical-axis Z depth."""
    H, W = depth_radial.shape
    fx = float(K[0, 0])
    fy = float(K[1, 1])
    cx = float(K[0, 2])
    cy = float(K[1, 2])
    u = np.arange(W, dtype=np.float32)[None, :]
    v = np.arange(H, dtype=np.float32)[:, None]
    ray_norm = np.sqrt(((u - cx) / fx) ** 2 + ((v - cy) / fy) ** 2 + 1.0)
    depth_z = depth_radial.astype(np.float32) / ray_norm
    return depth_z


def map_hypersim_nyu40(semantic_raw: np.ndarray) -> np.ndarray:
    """Map Hypersim NYU40 labels (1..40) to 0..39; all other values become ignore=255."""
    gt = np.full(semantic_raw.shape, 255, dtype=np.int64)
    valid = (semantic_raw >= 1) & (semantic_raw <= 40)
    gt[valid] = semantic_raw[valid].astype(np.int64) - 1
    return gt


class HypersimScene:
    def __init__(self, scene_dir: Path, cam: str = "cam_00"):
        self.scene_dir = Path(scene_dir)
        self.scene_name = self.scene_dir.name
        self.cam = cam

        meta_scene = pd.read_csv(self.scene_dir / "_detail" / "metadata_scene.csv")
        meta_map = dict(zip(meta_scene["parameter_name"], meta_scene["parameter_value"]))
        self.meters_per_asset_unit = float(meta_map["meters_per_asset_unit"])

        cam_dir = self.scene_dir / "_detail" / cam
        with h5py.File(cam_dir / "camera_keyframe_positions.hdf5", "r") as f:
            self.cam_positions_m = f["dataset"][:].astype(np.float64) * self.meters_per_asset_unit
        with h5py.File(cam_dir / "camera_keyframe_orientations.hdf5", "r") as f:
            self.cam_orientations_gl = f["dataset"][:].astype(np.float64)
        with h5py.File(cam_dir / "camera_keyframe_frame_indices.hdf5", "r") as f:
            kf_indices = f["dataset"][:].astype(int).tolist()
        self.frame_to_kf = {fid: idx for idx, fid in enumerate(kf_indices)}

        # OpenGL camera (+X right, +Y up, -Z forward) -> pinhole (+X right, +Y down, +Z forward)
        self._gl_to_cv = np.diag([1.0, -1.0, -1.0])

    def get_pose(self, frame_id: int) -> tuple[torch.Tensor, torch.Tensor]:
        kf = self.frame_to_kf[frame_id]
        R_gl = self.cam_orientations_gl[kf]
        R_wc = (R_gl @ self._gl_to_cv).astype(np.float32)
        t_wc = self.cam_positions_m[kf].astype(np.float32)
        return torch.from_numpy(R_wc), torch.from_numpy(t_wc)

    def load_frame(self, frame_id: int) -> dict:
        tag = f"frame.{frame_id:04d}"
        rgb_path = self.scene_dir / "images" / f"scene_{self.cam}_final_preview" / f"{tag}.tonemap.jpg"
        geom_dir = self.scene_dir / "images" / f"scene_{self.cam}_geometry_hdf5"
        depth_path = geom_dir / f"{tag}.depth_meters.hdf5"
        sem_path = geom_dir / f"{tag}.semantic.hdf5"
        pos_path = geom_dir / f"{tag}.position.hdf5"

        bgr = cv2.imread(str(rgb_path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(f"Missing RGB: {rgb_path}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        H, W = rgb.shape[:2]
        K = get_hypersim_intrinsics(W, H)

        with h5py.File(depth_path, "r") as f:
            depth_radial = f["dataset"][:].astype(np.float32)
        depth_z = radial_to_z_depth(depth_radial, K)

        with h5py.File(sem_path, "r") as f:
            sem_raw = f["dataset"][:]
        gt = map_hypersim_nyu40(sem_raw)

        pos_world_gt = None
        if pos_path.is_file():
            with h5py.File(pos_path, "r") as f:
                pos_world_gt = f["dataset"][:].astype(np.float32) * self.meters_per_asset_unit

        R_wc, t_wc = self.get_pose(frame_id)
        return {
            "frame_id": frame_id,
            "rgb": rgb,
            "depth_z": torch.from_numpy(depth_z),
            "gt": torch.from_numpy(gt),
            "K": K,
            "R_wc": R_wc,
            "t_wc": t_wc,
            "pos_world_gt": pos_world_gt,
        }


def verify_geometry_alignment(frame: dict) -> dict | None:
    """Compare backprojected world points against Hypersim position.hdf5 GT (in mm)."""
    pos_gt = frame.get("pos_world_gt")
    if pos_gt is None:
        return None
    from geometry import backproject, camera_to_world

    points_cam, pixel_uv = backproject(frame["depth_z"], frame["K"])
    points_world = camera_to_world(points_cam, frame["R_wc"], frame["t_wc"]).numpy()
    u = pixel_uv[:, 0].numpy()
    v = pixel_uv[:, 1].numpy()
    gt_pts = pos_gt[v, u]
    valid = np.all(np.isfinite(gt_pts), axis=-1) & np.all(np.isfinite(points_world), axis=-1)
    err_mm = np.linalg.norm(points_world[valid] - gt_pts[valid], axis=-1) * 1000.0
    return {
        "frame_id": frame["frame_id"],
        "valid_points": int(valid.sum()),
        "mean_error_mm": float(err_mm.mean()),
        "median_error_mm": float(np.median(err_mm)),
        "p99_error_mm": float(np.percentile(err_mm, 99)),
    }
