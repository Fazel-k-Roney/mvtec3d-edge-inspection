"""3D branch: FPFH features on the organized point cloud (BTF-style baseline)."""

import numpy as np
import open3d as o3d


def resize_organized(xyz: np.ndarray, mask: np.ndarray, size: int):
    """Nearest-neighbour resize of an organized cloud (H, W, 3) and its mask to (size, size)."""
    h, w = mask.shape
    rows = (np.arange(size) * h / size).astype(int)
    cols = (np.arange(size) * w / size).astype(int)
    return xyz[rows][:, cols], mask[rows][:, cols]


def point_spacing(points: np.ndarray) -> float:
    """Median distance from each point to its nearest neighbour."""
    pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))
    return float(np.median(np.asarray(pcd.compute_nearest_neighbor_distance())))


def fpfh_map(
    xyz: np.ndarray,
    foreground: np.ndarray,
    size: int = 224,
    k_normal: float = 4.0,
    k_feature: float = 10.0,
):
    """FPFH per foreground point on a size x size organized grid.

    Radii are multiples of the median point spacing, so they adapt to the data scale.
    Returns feat_map (size, size, 33), normal_map (size, size, 3), valid mask, spacing.
    """
    valid_full = foreground & np.any(xyz != 0, axis=-1)
    xyz_s, valid = resize_organized(xyz, valid_full, size)
    points = xyz_s[valid].astype(np.float64)

    spacing = point_spacing(points)
    pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))
    pcd.estimate_normals(
        o3d.geometry.KDTreeSearchParamHybrid(radius=k_normal * spacing, max_nn=30)
    )
    pcd.orient_normals_towards_camera_location(np.zeros(3))
    fpfh = o3d.pipelines.registration.compute_fpfh_feature(
        pcd, o3d.geometry.KDTreeSearchParamHybrid(radius=k_feature * spacing, max_nn=100)
    )

    feat_map = np.zeros((size, size, 33), np.float32)
    feat_map[valid] = np.asarray(fpfh.data).T
    normal_map = np.zeros((size, size, 3), np.float32)
    normal_map[valid] = np.asarray(pcd.normals)
    return feat_map, normal_map, valid, spacing


def pool_to_grid(feat_map: np.ndarray, valid: np.ndarray, grid: int = 28) -> np.ndarray:
    """Average the features of valid points inside each patch -> (grid, grid, C)."""
    size, _, c = feat_map.shape
    s = size // grid
    total = feat_map.reshape(grid, s, grid, s, c).sum(axis=(1, 3))
    count = valid.reshape(grid, s, grid, s).sum(axis=(1, 3))
    return total / np.maximum(count, 1)[..., None]
