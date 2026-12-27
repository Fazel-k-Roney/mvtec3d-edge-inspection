"""Point-cloud preprocessing: remove the table plane with RANSAC."""

import numpy as np
import open3d as o3d


def remove_plane(
    xyz: np.ndarray, distance: float = 0.005, iterations: int = 1000
) -> tuple[np.ndarray, np.ndarray]:
    """Fit the table plane with RANSAC and return (foreground mask (H, W), plane a, b, c, d)."""
    valid = ~(xyz == 0).all(axis=2)
    points = xyz[valid].astype(np.float64)

    pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))
    plane, inliers = pcd.segment_plane(
        distance_threshold=distance, ransac_n=3, num_iterations=iterations
    )

    keep = np.ones(len(points), dtype=bool)
    keep[inliers] = False
    foreground = np.zeros(xyz.shape[:2], dtype=bool)
    foreground[valid] = keep
    return foreground, np.asarray(plane)
