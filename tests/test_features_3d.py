import numpy as np

from inspect3d.features_3d import fpfh_map, pool_to_grid


def test_pool_averages_only_valid_points():
    feats = np.zeros((56, 56, 2), np.float32)
    valid = np.zeros((56, 56), bool)
    feats[0, 0] = [4.0, 2.0]
    valid[0, 0] = True  # one valid point in patch (0, 0)
    grid = pool_to_grid(feats, valid, grid=28)
    assert grid.shape == (28, 28, 2)
    assert np.allclose(grid[0, 0], [4.0, 2.0])
    assert np.allclose(grid[1:, 1:], 0)


def test_fpfh_on_synthetic_dome():
    yy, xx = np.mgrid[-1:1:100j, -1:1:100j]
    z = 1.0 - 0.2 * np.exp(-(xx**2 + yy**2) * 4)
    xyz = np.stack([xx * 0.05, yy * 0.05, z], -1).astype(np.float32)
    fg = np.ones((100, 100), bool)
    feats, normals, valid, spacing = fpfh_map(xyz, fg, size=56)
    assert feats.shape == (56, 56, 33)
    assert valid.all() and spacing > 0
    assert np.allclose(np.linalg.norm(normals[valid], axis=-1), 1, atol=1e-3)
